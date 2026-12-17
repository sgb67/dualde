"""Stability scan with SPURS.

The deconvolution in :mod:`dualde.deconvolution` separates evolutionary
constraint from stability, which needs a stability prediction per
substitution that is *independent* of the evolutionary signal. SPURS supplies
it: a structure-conditioned predictor scored against a PDB chain, so it knows
nothing about the alignment the Potts model was fitted to.

NUMBERING IS THE WHOLE DIFFICULTY. SPURS scores against a structure, while
everything else in dualde is indexed by UniProt position. Three numbering
systems have to line up: UniProt position (what the coupling graph and
routing use), SEQRES index (position in the chain's declared sequence), and
PDB residue number (what the ATOM records actually say, which can start
anywhere and skip). The mapping comes from SIFTS, and evedesign's SPURS
wrapper already implements it -- so this module passes explicit paths into
that wrapper rather than re-deriving anything. :mod:`dualde.mapping` holds
dualde's own copy of the same machinery; the two must not disagree about a
residue, which is why nothing here recomputes a mapping.

SIGN CONVENTION, measured rather than assumed. The ``spurs`` column in the
shipped tables is raw ddG: **destabilizing is positive**. Two independent
checks on examples/NUDT15_HUMAN agree -- X->P is the most positive
substitution (+1.70 mean, with X->G second), and ``spurs`` correlates with
the experimental stability DMS at rho = -0.64.

The quantity the deconvolution actually consumes is ``neg_spurs``, which
:func:`dualde.deconvolution.merge_evo_spurs_dms` derives as ``-spurs``, and
which is therefore **stabilizing-positive** (rho = +0.64 against the same
experimental data). That is the convention to reason in.

So this module emits raw ddG to match the shipped tables, i.e.
``negate_ddg=False`` -- note this is the opposite of evedesign's own default.
Getting it backwards would not raise anything; it would silently invert the
stability axis of the deconvolution. :func:`sign_convention` exists so the
question can be answered from a table instead of trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

__all__ = [
    "StabilityScan",
    "scan_to_long",
    "run_spurs_scan",
    "sign_convention",
    "spurs_available",
]

#: Column the rest of dualde reads a stability score from; matches the
#: shipped examples/<protein>/scores/*_spurs.csv.
SCORE_COLUMN = "spurs"

#: The 20 residues SPURS scores. Anything outside this is not a substitution
#: the model can speak to.
SPURS_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


@dataclass
class StabilityScan:
    """Result of a SPURS scan over one chain."""

    scores: "pd.DataFrame"
    pdb_id: str
    chain: str
    n_positions: int
    n_mutants: int
    negate_ddg: bool
    out_csv: Path | None = None

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.scores.to_csv(path, index=False)
        self.out_csv = path
        return path


def spurs_available() -> tuple[bool, str]:
    """Whether the SPURS model can be constructed here.

    Returns ``(ok, reason)`` rather than raising, so a caller can degrade
    gracefully: the alignment, couplings and routing stages are all useful
    without a stability scan -- only the deconvolution needs one.
    """
    try:
        from evedesign.models.spurs import IMPORT_AVAILABLE
    except ImportError as exc:
        return False, f"evedesign.models.spurs not importable: {exc}"
    if not IMPORT_AVAILABLE:
        return False, (
            "the SPURS package is not installed. Install the local repo with "
            "`pip install -e ./SPURS --no-deps`; note the PyPI package named "
            "'spurs' is unrelated and must not be used."
        )
    return True, "ok"


def scan_to_long(scan_df: "pd.DataFrame") -> "pd.DataFrame":
    """Reshape evedesign's wide scan into dualde's per-substitution table.

    ``single_mutation_scan`` returns a frame indexed by ``(entity, pos, ref)``
    with one column per amino acid. dualde's merge expects one row per
    substitution with ``mutant``/``spurs``/``wt``/``subs``/``uniprot_position``,
    so this melts the matrix and drops the synonymous diagonal, where the
    wild-type residue scores a structural zero that would otherwise look like
    a real neutral prediction.
    """
    import pandas as pd

    frame = scan_df.copy()
    if not isinstance(frame.index, pd.MultiIndex) or frame.index.nlevels != 3:
        raise ValueError(
            "expected a (entity, pos, ref) MultiIndex from "
            f"single_mutation_scan, got {frame.index!r}"
        )
    frame.index = frame.index.set_names(["entity", "pos", "ref"])
    keep = [c for c in frame.columns if c in set(SPURS_ALPHABET)]
    long = (
        frame[keep]
        .stack(future_stack=True)
        .rename(SCORE_COLUMN)
        .reset_index()
        .rename(columns={"level_3": "subs", "ref": "wt", "pos": "uniprot_position"})
    )
    if "subs" not in long.columns:
        long = long.rename(columns={long.columns[3]: "subs"})

    long = long[long["wt"] != long["subs"]].copy()
    long["mutant"] = (
        long["wt"].astype(str)
        + long["uniprot_position"].astype(int).astype(str)
        + long["subs"].astype(str)
    )
    long = long.dropna(subset=[SCORE_COLUMN])
    return long[["mutant", SCORE_COLUMN, "wt", "subs", "uniprot_position"]].reset_index(
        drop=True
    )


def sign_convention(
    scores: "pd.DataFrame",
    score_col: str = SCORE_COLUMN,
) -> tuple[str, float]:
    """Report which sign convention a stability table is in, from its content.

    Substitutions to proline and glycine are destabilizing far more often
    than not -- proline breaks backbone hydrogen bonding and restricts phi,
    glycine adds backbone entropy. So the mean score of ``X->P`` and ``X->G``
    relative to all other substitutions tells us which way the axis points,
    without needing experimental data or trusting a flag.

    Returns ``(convention, margin)`` where convention is
    ``"destabilizing_positive"`` (raw ddG, what the shipped tables use),
    ``"stabilizing_positive"`` (negated), or ``"unclear"`` when the margin is
    too small to call -- which usually means the table is not a stability
    scan at all.

    >>> convention, _ = sign_convention(pd.read_csv("scores/5lpg_spurs.csv"))
    >>> convention
    'destabilizing_positive'
    """
    if score_col not in scores.columns or "subs" not in scores.columns:
        raise ValueError(
            f"need {score_col!r} and 'subs' columns; got {list(scores.columns)}"
        )
    breakers = scores["subs"].isin(["P", "G"])
    if not breakers.any() or breakers.all():
        return "unclear", 0.0

    margin = float(
        scores.loc[breakers, score_col].mean()
        - scores.loc[~breakers, score_col].mean()
    )
    spread = float(scores[score_col].std())
    if spread == 0 or abs(margin) < 0.1 * spread:
        return "unclear", margin
    return (
        "destabilizing_positive" if margin > 0 else "stabilizing_positive"
    ), margin


def run_spurs_scan(
    *,
    sequence: str,
    pdb_id: str,
    chain: str = "A",
    uniprot_id: str | None = None,
    out_csv: str | Path | None = None,
    positions: Sequence[int] | None = None,
    sifts_table: str | Path | None = None,
    json_mapping_path: str | Path | None = None,
    pdb_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    negate_ddg: bool = False,
    device: str = "cpu",
    logger: Callable[[str], None] = print,
) -> StabilityScan:
    """Score every single substitution against a structure.

    Parameters
    ----------
    sequence
        The UniProt sequence the rest of the pipeline is indexed by. The
        returned table is in that numbering.
    positions
        1-based positions to scan. ``None`` scans every position that maps
        onto the structure, which is the usual case and what keeps the
        deconvolution comparable across the protein.
    sifts_table, json_mapping_path
        How UniProt positions are placed onto the structure.
        ``json_mapping_path`` wins if both are given. Leaving both unset
        falls back to the wrapper's own default SIFTS table.
    negate_ddg
        ``False`` (default) emits raw ddG, destabilizing-positive, matching
        the shipped score tables. This deliberately differs from evedesign's
        own default -- see the module docstring on the sign convention.

    Notes
    -----
    Loads a torch model. After plmc this is the most expensive step in the
    pipeline: a few hundred positions x 19 substitutions belongs on a compute
    node, not a login session.
    """
    ok, reason = spurs_available()
    if not ok:
        raise ImportError(reason)

    from evedesign.models.spurs import SPURS
    from evedesign.system import Protein, System

    kwargs: dict[str, Any] = {
        "pdb_id": pdb_id,
        "chain": chain,
        "negate_ddg": negate_ddg,
        "device": device,
    }
    if uniprot_id is not None:
        kwargs["uniprot_id"] = uniprot_id
    if json_mapping_path is not None:
        kwargs["json_mapping_path"] = str(json_mapping_path)
    elif sifts_table is not None:
        kwargs["sifts_table"] = str(sifts_table)
    if pdb_path is not None:
        kwargs["pdb_path"] = str(pdb_path)
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)

    # Two things evedesign is strict about here. The entity keyword is `id`,
    # not `name` -- BiopolymerEntity takes (rep, id, first_index, ...). And
    # `rep` must be a str or a numpy array of dtype "U1"; a list of single
    # characters looks equivalent but fails in _rep_to_np_array. first_index
    # stays at its default of 1 because `sequence` is the full UniProt
    # sequence, and the scan reports uniprot_position against it.
    # SPURS.build() resolves the UniProt accession as `self.uniprot_id or
    # target.id`, so the entity id is the fallback when uniprot_id is not
    # given. Naming the entity after the PDB would silently feed a PDB code
    # into a UniProt lookup, so prefer the accession when we have one.
    system = System(
        entities=[Protein(id=(uniprot_id or pdb_id), rep=str(sequence))]
    )

    logger(
        f"[stability] SPURS on {pdb_id}_{chain}: {len(sequence)} residues, "
        f"device={device}, negate_ddg={negate_ddg}"
    )
    model = SPURS(**kwargs)
    model.build(system)

    # rep_to_instance() materialises the wild-type instance the scan is
    # defined relative to; SPURS compares every substitution against it.
    instance = system.rep_to_instance()
    scan_kwargs: dict[str, Any] = {}
    if positions is not None:
        scan_kwargs.update(entity=0, positions=list(positions))
    wide = model.single_mutation_scan(instance, **scan_kwargs)

    long = scan_to_long(wide)
    scan = StabilityScan(
        scores=long,
        pdb_id=pdb_id,
        chain=chain,
        n_positions=int(long["uniprot_position"].nunique()),
        n_mutants=len(long),
        negate_ddg=negate_ddg,
    )
    logger(
        f"[stability] {scan.n_mutants} substitutions at {scan.n_positions} positions"
    )

    if out_csv is not None:
        scan.to_csv(out_csv)
        logger(f"[stability] wrote {out_csv}")
    return scan
