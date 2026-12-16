"""End-to-end orchestration: sequence in, paths out.

Five stages, each resumable and each writing to a predictable place under
the run directory::

    align       query.fasta            -> msa/<name>.a3m
    couplings   msa/<name>.a3m         -> evc/<name>/couplings/*_CouplingScoresCompared_all.csv
                                          evc/<name>/compare/aux/      (homologous structures)
    stability   structure + sequence   -> scores/<pdb>_spurs.csv
    deconvolve  scores/*               -> deconvolution/merged.csv
    route       couplings + scores     -> routing/paths.csv

Stages are skipped when their output already exists, so a run that dies in
the expensive middle can be restarted without repeating the cheap start.
Pass ``overwrite=True`` to force.

WHERE THE WORK ACTUALLY GOES. Two stages are heavy and belong on a compute
node rather than a login session: ``couplings`` (plmc, which scales with
number of sequences x length^2) and ``stability`` (a torch model). ``align``
is almost pure waiting on the API, and ``deconvolve``/``route`` are cheap.
:func:`stage_costs` spells this out so a caller can split the run across
machines rather than discovering the limit by being killed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

__all__ = [
    "PipelineConfig",
    "STAGES",
    "stage_costs",
    "run_pipeline",
]

STAGES = ("align", "couplings", "stability", "deconvolve", "route")


def stage_costs() -> dict[str, str]:
    """Rough cost of each stage, for deciding what to submit where."""
    return {
        "align": "light cpu, hours of waiting on the API; chunked, resumable",
        "couplings": "HEAVY - plmc, scales with n_seqs x L^2; submit to a compute node",
        "stability": "heavy - torch model on CPU; submit to a compute node",
        "deconvolve": "light - table joins",
        "route": "light - graph search",
    }


@dataclass
class PipelineConfig:
    """Everything one protein needs to go from sequence to paths.

    Mirrors the ``examples/<protein>/config.json`` schema that the notebooks
    already use, extended with the few fields the generative stages need
    (sequence source, SIFTS and tool paths).
    """

    protein: str
    sequence: str
    run_dir: Path

    # structure
    pdb_id: str | None = None
    chain: str = "A"
    uniprot_ac: str | None = None
    ligand_names: list[str] = field(default_factory=list)

    # external resources
    sifts_mapping_table: Path | None = None
    sifts_sequence_db: Path | None = None
    plmc_binary: str = "plmc"
    jackhmmer_binary: str = "jackhmmer"

    # knobs that carry through to the existing routing code
    dist_cutoff: float = 5.0
    prob_threshold: float = 0.7
    n_paths: int = 5
    first_index: int = 1

    # alignment
    chunk_size: int = 10
    use_filter: bool = False

    # deconvolution / routing
    #
    # The wild-type reference is 0 for both axes on a prediction-only run:
    # EVcouplings mutation effects are log-odds against the wild-type
    # sequence and a SPURS ddG is a difference from the wild-type structure.
    # A DMS-backed run overrides these with values read off its own
    # distributions (the examples use 0.45/0.45).
    activity_wt: float = 0.0
    abundance_wt: float = 0.0
    evo_col: str = "prediction_epistatic"
    score_col: str = "EVmutation_neg_spurs_model"
    low_score_percentile: float = 1.0
    functional_dist_cutoff: float = 3.5
    #: Active-site residues given directly, in the coupling table's numbering.
    #: When None the sources are derived from ligand contacts instead, which
    #: needs a contacts table (see :mod:`dualde.contacts`).
    source_positions: list[int] | None = None

    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path, sequence: str, run_dir: str | Path) -> "PipelineConfig":
        """Build from an existing ``config.json``, so the examples still work."""
        cfg = json.loads(Path(path).read_text())
        known = {
            "protein", "pdb_id", "chain", "uniprot_ac", "ligand_names",
            "dist_cutoff", "prob_threshold", "n_paths",
            "activity_wt", "abundance_wt", "score_col",
            "low_score_percentile", "functional_dist_cutoff",
            "source_positions",
        }
        kwargs = {k: v for k, v in cfg.items() if k in known}
        extra = {k: v for k, v in cfg.items() if k not in known}
        return cls(sequence=sequence, run_dir=Path(run_dir), extra=extra, **kwargs)

    # --- derived paths -------------------------------------------------
    @property
    def msa_dir(self) -> Path:
        return self.run_dir / "msa"

    @property
    def a3m_path(self) -> Path:
        return self.msa_dir / f"{self.protein}.a3m"

    @property
    def evc_prefix(self) -> Path:
        return self.run_dir / "evc" / self.protein

    @property
    def focus_alignment(self) -> Path:
        return self.run_dir / "evc" / f"{self.protein}_focus.fasta"

    @property
    def query_fasta(self) -> Path:
        return self.run_dir / f"{self.protein}.fasta"

    @property
    def spurs_csv(self) -> Path:
        return self.run_dir / "scores" / f"{self.pdb_id or 'structure'}_spurs.csv"

    @property
    def merged_csv(self) -> Path:
        return self.run_dir / "deconvolution" / "merged.csv"

    @property
    def paths_csv(self) -> Path:
        return self.run_dir / "routing" / "paths.csv"

    @property
    def contacts_csv(self) -> Path:
        """Optional ligand/protein contact table, if one has been built."""
        return self.run_dir / "contacts" / "contacts.csv"

    def mutation_matrix(self) -> Path | None:
        """The mutate-stage single mutant matrix, once it exists."""
        hits = sorted(self.evc_prefix.parent.glob("**/*_single_mutant_matrix.csv"))
        return hits[0] if hits else None

    def couplings_csv(self) -> Path | None:
        """The compare-stage table, once it exists.

        Located by glob rather than construction because EVcouplings names
        it from its own prefix, which it may adjust.
        """
        hits = sorted(self.evc_prefix.parent.glob("**/*CouplingScoresCompared_all.csv"))
        return hits[0] if hits else None


def _write_query_fasta(config: PipelineConfig) -> Path:
    path = config.query_fasta
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f">{config.protein}\n{config.sequence}\n")
    return path


def run_pipeline(
    config: PipelineConfig,
    stages: Sequence[str] = STAGES,
    *,
    overwrite: bool = False,
    logger: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the requested stages in order, skipping completed ones.

    Returns a dict of what each stage produced or why it was skipped, so a
    caller can tell "already done" apart from "did not run".
    """
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; valid: {list(STAGES)}")

    config.run_dir = Path(config.run_dir)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {}
    _write_query_fasta(config)

    if "align" in stages:
        state["align"] = _stage_align(config, overwrite=overwrite, logger=logger)
    if "couplings" in stages:
        state["couplings"] = _stage_couplings(config, overwrite=overwrite, logger=logger)
    if "stability" in stages:
        state["stability"] = _stage_stability(config, overwrite=overwrite, logger=logger)
    if "deconvolve" in stages:
        state["deconvolve"] = _stage_deconvolve(
            config, overwrite=overwrite, logger=logger
        )
    if "route" in stages:
        state["route"] = _stage_route(config, overwrite=overwrite, logger=logger)
    return state


def _stage_align(config: PipelineConfig, *, overwrite: bool, logger) -> dict[str, Any]:
    from dualde.align import count_a3m_sequences, run_colabfold_msa

    if config.a3m_path.is_file() and not overwrite:
        n = count_a3m_sequences(config.a3m_path)
        logger(f"[pipeline] align: reusing {config.a3m_path} ({n} sequences)")
        return {"status": "skipped", "path": config.a3m_path, "n_sequences": n}

    result = run_colabfold_msa(
        [(config.protein, config.sequence)],
        config.msa_dir,
        chunk_size=config.chunk_size,
        use_filter=config.use_filter,
        overwrite=overwrite,
        logger=logger,
    )
    result.raise_if_incomplete()
    return {
        "status": "built",
        "path": config.a3m_path,
        "n_sequences": count_a3m_sequences(config.a3m_path),
    }


def _stage_couplings(config: PipelineConfig, *, overwrite: bool, logger) -> dict[str, Any]:
    from dualde.couplings import a3m_to_focus_alignment, build_config, run_couplings

    existing = config.couplings_csv()
    if existing is not None and not overwrite:
        logger(f"[pipeline] couplings: reusing {existing}")
        return {"status": "skipped", "path": existing}

    if not config.a3m_path.is_file():
        raise FileNotFoundError(
            f"no alignment at {config.a3m_path}; run the align stage first"
        )
    if config.sifts_mapping_table is None or config.sifts_sequence_db is None:
        raise ValueError(
            "couplings needs sifts_mapping_table and sifts_sequence_db. These "
            "are ~85 MB together and EVcouplings generates them itself if the "
            "paths do not exist yet."
        )

    stats = a3m_to_focus_alignment(
        config.a3m_path,
        config.focus_alignment,
        query_id=config.uniprot_ac or config.protein,
        first_index=config.first_index,
        logger=logger,
    )

    evc_config = build_config(
        prefix=str(config.evc_prefix),
        sequence_id=config.uniprot_ac or config.protein,
        alignment_file=config.focus_alignment,
        sequence_file=config.query_fasta,
        sifts_mapping_table=config.sifts_mapping_table,
        sifts_sequence_db=config.sifts_sequence_db,
        plmc_binary=config.plmc_binary,
        jackhmmer_binary=config.jackhmmer_binary,
        first_index=config.first_index,
        distance_cutoff=config.dist_cutoff,
    )
    outcfg = run_couplings(evc_config, logger=logger)
    return {
        "status": "built",
        "path": config.couplings_csv(),
        "alignment_stats": stats,
        "outcfg": outcfg,
    }


def _stage_stability(config: PipelineConfig, *, overwrite: bool, logger) -> dict[str, Any]:
    from dualde.stability import run_spurs_scan, spurs_available

    if config.spurs_csv.is_file() and not overwrite:
        logger(f"[pipeline] stability: reusing {config.spurs_csv}")
        return {"status": "skipped", "path": config.spurs_csv}

    ok, reason = spurs_available()
    if not ok:
        logger(f"[pipeline] stability: unavailable, {reason}")
        return {"status": "unavailable", "reason": reason}
    if config.pdb_id is None:
        raise ValueError("stability needs pdb_id: SPURS scores against a structure")

    scan = run_spurs_scan(
        sequence=config.sequence,
        pdb_id=config.pdb_id,
        chain=config.chain,
        uniprot_id=config.uniprot_ac,
        out_csv=config.spurs_csv,
        sifts_table=config.sifts_mapping_table,
        logger=logger,
    )
    return {"status": "built", "path": config.spurs_csv, "n_mutants": scan.n_mutants}


def _stage_deconvolve(config: PipelineConfig, *, overwrite: bool, logger) -> dict[str, Any]:
    """Join the evolutionary and stability axes, then separate them.

    The evolutionary score predicts total fitness and so has the stability
    signal folded into it. The rank-difference KDE in
    :mod:`dualde.deconvolution` is what pulls them apart, scoring each mutant
    on how much more tolerated it is by stability than by evolution. Those
    are the positions where function, not folding, is the constraint.
    """
    import pandas as pd

    from dualde.contacts import attach_minimum_distance
    from dualde.couplings import read_mutation_matrix
    from dualde.deconvolution import deconvolve_evo_vs_stability, merge_evo_spurs

    if config.merged_csv.is_file() and not overwrite:
        logger(f"[pipeline] deconvolve: reusing {config.merged_csv}")
        return {"status": "skipped", "path": config.merged_csv}

    matrix = config.mutation_matrix()
    if matrix is None:
        raise FileNotFoundError(
            "no single mutant matrix under "
            f"{config.evc_prefix.parent}; run the couplings stage with "
            "run_mutate=True (it is the mutate stage that writes it)"
        )
    if not config.spurs_csv.is_file():
        raise FileNotFoundError(
            f"no SPURS scan at {config.spurs_csv}; run the stability stage"
        )

    evo = read_mutation_matrix(matrix, evo_col=config.evo_col)
    spurs = pd.read_csv(config.spurs_csv)
    merged = merge_evo_spurs(evo, spurs)
    logger(
        f"[pipeline] deconvolve: {len(evo)} predicted x {len(spurs)} scanned "
        f"-> {len(merged)} mutants in common"
    )

    # minimum_distance marks residues at the functional site. It comes from a
    # structure, so it is only available when contacts have been computed;
    # without it every position reads as non-functional, which is the honest
    # answer rather than a guess.
    if config.contacts_csv.is_file():
        merged = attach_minimum_distance(merged, pd.read_csv(config.contacts_csv))
        logger(f"[pipeline] deconvolve: distances from {config.contacts_csv}")
    elif "minimum_distance" not in merged.columns:
        merged["minimum_distance"] = float("nan")
        logger(
            "[pipeline] deconvolve: no contacts table, minimum_distance is NaN "
            "(functional_site will be False everywhere; routing sources should "
            "come from source_positions)"
        )

    scored = deconvolve_evo_vs_stability(
        merged, evo_cols=("EVmutation",), stability_cols=("neg_spurs",)
    )
    if config.score_col not in scored.columns:
        raise RuntimeError(
            f"deconvolution did not produce score_col '{config.score_col}'; "
            f"it produced {[c for c in scored.columns if c.endswith('_model')]}"
        )

    config.merged_csv.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(config.merged_csv, index=False)
    logger(f"[pipeline] deconvolve: wrote {config.merged_csv} ({len(scored)} rows)")
    return {
        "status": "built",
        "path": config.merged_csv,
        "n_mutants": len(scored),
        "score_col": config.score_col,
    }


def _stage_route(config: PipelineConfig, *, overwrite: bool, logger) -> dict[str, Any]:
    """Find coupling paths from the active site to the deconvolved targets."""
    import pandas as pd

    from dualde.routing import run_information_transfer_pipeline

    if config.paths_csv.is_file() and not overwrite:
        logger(f"[pipeline] route: reusing {config.paths_csv}")
        return {"status": "skipped", "path": config.paths_csv}

    if not config.merged_csv.is_file():
        raise FileNotFoundError(
            f"no merged scores at {config.merged_csv}; run the deconvolve stage"
        )
    couplings = config.couplings_csv()
    if couplings is None:
        raise FileNotFoundError(
            f"no CouplingScoresCompared_all.csv under {config.evc_prefix.parent}; "
            "run the couplings stage"
        )

    functional_file = config.contacts_csv if config.contacts_csv.is_file() else None
    if config.source_positions is None and functional_file is None:
        raise ValueError(
            "routing needs sources: either set source_positions to the "
            "active-site residues, or build a contacts table so they can be "
            "derived from ligand_names"
        )

    result = run_information_transfer_pipeline(
        all_merged_df=pd.read_csv(config.merged_csv),
        couplings_file=str(couplings),
        functional_residues_file=str(functional_file) if functional_file else None,
        active_site_ligands=config.ligand_names,
        activity_wt=config.activity_wt,
        abundance_wt=config.abundance_wt,
        score_col=config.score_col,
        low_score_percentile=config.low_score_percentile,
        prob_threshold=config.prob_threshold,
        n_paths=config.n_paths,
        weighted=True,
        dist_cutoff=config.dist_cutoff,
        functional_dist_cutoff=config.functional_dist_cutoff,
        seq_len=len(config.sequence),
        verbose=False,
        source_positions=config.source_positions,
    )

    paths_df = result["paths_df"]
    config.paths_csv.parent.mkdir(parents=True, exist_ok=True)
    paths_df.to_csv(config.paths_csv, index=False)
    checks = result.get("endpoint_checks", {})
    # Report sources that produced a path separately from sources requested:
    # a position can be in the graph and still have nothing above the
    # probability threshold, and conflating the two hides that.
    used = sorted({int(s) for s in paths_df["source"]}) if len(paths_df) else []
    logger(
        f"[pipeline] route: {len(paths_df)} paths; "
        f"{len(used)} of {checks.get('n_active_site_sources', '?')} sources "
        f"reached {paths_df['target'].nunique() if len(paths_df) else 0} of "
        f"{checks.get('n_targets', '?')} targets -> {config.paths_csv}"
    )
    return {
        "status": "built",
        "path": config.paths_csv,
        "n_paths": len(paths_df),
        "sources_requested": checks.get("active_site_positions"),
        "sources_with_paths": used,
        "targets": checks.get("target_positions"),
    }
