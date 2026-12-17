"""Fit an EVcouplings Potts model and compare it against known structures.

This stage turns an alignment into the two things the rest of dualde needs:
the **coupling graph** (``*_CouplingScoresCompared_all.csv``, carrying ``i``,
``j``, ``cn``, ``probability`` and the structural ``dist``) and the
**homologous structures** that EVcouplings selected and renumbered, under
``<prefix>/compare/aux``.

WHY NO LARGE SEQUENCE DATABASE IS NEEDED. EVcouplings normally starts from a
jackhmmer search against UniRef, which is why it is usually bound to a
multi-hundred-GB database. Here the alignment already exists -- fetched from
the ColabFold API by :mod:`dualde.align` -- so the pipeline runs with
``align: protocol: existing``, which takes the alignment as given and skips
the search entirely. What remains needs only:

* **SIFTS**, for the UniProt-to-PDB residue mapping. Two files, ~85 MB
  together, and EVcouplings generates them itself if the paths do not exist.
* **structures**, fetched on demand from RCSB as ``.cif.gz``/``.bcif.gz``.
  No local PDB mirror.
* **plmc**, for the pseudo-likelihood fit. The one genuinely heavy step.

TWO THINGS THAT WILL BITE IF IGNORED.

*The query header.* ColabFold rewrites headers to ``101, 102, ...`` before
submitting, so record 1 of a returned a3m is ``>101``, not an accession.
EVcouplings finds its focus sequence by ``id.startswith(sequence_id)`` and
raises if there is no match, so :func:`a3m_to_focus_alignment` restores a
real identifier.

*Alignment size.* ``nofilter`` alignments reach ~10^6 sequences. plmc cost
scales with (number of sequences) x (length)^2, so the EVcouplings
``seqid_filter`` / coverage settings are not cosmetic here -- without them
the couplings stage is intractable. Defaults below are deliberately set to
filter rather than to preserve every sequence.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
import warnings
from pathlib import Path
from typing import Any, Callable, Iterator

__all__ = [
    "A3MStats",
    "a3m_to_focus_alignment",
    "build_config",
    "filter_a3m_diversity",
    "find_sample_config",
    "iter_a3m",
    "read_mutation_matrix",
    "run_couplings",
]

#: Characters an a3m uses for an insertion relative to the query. Dropping
#: these columns is what converts a3m into a fixed-width alignment.
_INSERT_GAP = "."

#: Lowercase letters mark insertions in a3m; uppercase and ``-`` are the
#: match columns that survive conversion.
_DROP = {chr(c) for c in range(ord("a"), ord("z") + 1)} | {_INSERT_GAP}
_DROP_TABLE = {ord(c): None for c in _DROP}


@dataclass
class A3MStats:
    """What :func:`a3m_to_focus_alignment` did."""

    n_in: int
    n_written: int
    n_dropped_length: int
    n_dropped_empty: int
    query_id: str
    query_length: int

    @property
    def n_dropped(self) -> int:
        return self.n_dropped_length + self.n_dropped_empty


def iter_a3m(path: str | Path) -> Iterator[tuple[str, str]]:
    """Stream ``(header, sequence)`` from an a3m or FASTA.

    These files reach hundreds of MB, so nothing here holds more than one
    record at a time. Transparently reads ``.gz``.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    header: str | None = None
    chunks: list[str] = []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def a3m_to_focus_alignment(
    a3m_path: str | Path,
    out_path: str | Path,
    query_id: str,
    *,
    first_index: int = 1,
    max_sequences: int | None = None,
    logger: Callable[[str], None] = print,
) -> A3MStats:
    """Convert an a3m into a fixed-width FASTA that EVcouplings can read.

    Two transformations, both required:

    1. **Drop insertion columns.** a3m marks insertions relative to the query
       with lowercase letters and ``.``; removing them leaves every record at
       the query's length, which is what a Potts model is defined over.
       Insertions carry no information plmc can use.
    2. **Restore the query identifier.** Record 1 arrives as the server's
       ``>101`` placeholder. It is rewritten to ``<query_id>/<start>-<end>``,
       the header form EVcouplings parses for region information.

    Rows that do not come out at the query length are dropped rather than
    silently misaligning the model, and counted in the returned stats.

    Parameters
    ----------
    max_sequences
        Optional hard cap, applied after conversion **in file order**. A
        ColabFold a3m is ordered by the search, roughly by similarity to the
        query, so truncating keeps the closest homologues and throws away the
        diversity the coupling model depends on. It is here for quick tests
        only.

        To actually reduce depth, filter the a3m *before* calling this, with
        :func:`filter_a3m_diversity`, which keeps the most diverse subset.
        That matters at scale: EVcouplings' sequence reweighting is
        O(N^2 * L), so an alignment of 10^5-10^6 sequences has to be reduced
        before it can be fitted at all.
    """
    a3m_path, out_path = Path(a3m_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = iter_a3m(a3m_path)
    try:
        _, query_raw = next(records)
    except StopIteration:
        raise ValueError(f"{a3m_path} is empty") from None

    query = query_raw.translate(_DROP_TABLE).replace("-", "")
    if not query:
        raise ValueError(f"{a3m_path}: query record has no residues")
    length = len(query)
    end = first_index + length - 1
    header = f"{query_id}/{first_index}-{end}"

    n_in = 1
    n_written = 1
    n_len = 0
    n_empty = 0

    tmp = out_path.with_suffix(out_path.suffix + ".partial")
    with open(tmp, "w") as out:
        out.write(f">{header}\n{query}\n")
        for raw_header, raw_seq in records:
            n_in += 1
            seq = raw_seq.translate(_DROP_TABLE)
            if len(seq) != length:
                n_len += 1
                continue
            if not seq.strip("-"):
                n_empty += 1
                continue
            if max_sequences is not None and n_written >= max_sequences:
                break
            name = raw_header.split()[0] if raw_header else f"seq{n_in}"
            out.write(f">{name}\n{seq}\n")
            n_written += 1
    tmp.replace(out_path)

    stats = A3MStats(
        n_in=n_in,
        n_written=n_written,
        n_dropped_length=n_len,
        n_dropped_empty=n_empty,
        query_id=query_id,
        query_length=length,
    )
    logger(
        f"[couplings] {a3m_path.name}: {n_in} -> {n_written} sequences "
        f"at L={length} (dropped {n_len} wrong-length, {n_empty} all-gap)"
    )
    return stats


def find_sample_config(explicit: str | Path | None = None) -> Path:
    """Locate EVcouplings' shipped monomer config, used as the template.

    EVcouplings' three stages between them require ~98 config keys, many of
    which are irrelevant to this pipeline but still validated up front.
    Enumerating them by hand does not converge and silently rots whenever
    upstream adds one, so the shipped sample config is the base and only the
    keys that matter here are overridden.
    """
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"sample config not found: {path}")
        return path

    import evcouplings

    pkg = Path(evcouplings.__file__).resolve().parent
    for candidate in (
        pkg.parent / "config" / "sample_config_monomer.txt",
        pkg / "config" / "sample_config_monomer.txt",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "could not find sample_config_monomer.txt next to the evcouplings "
        f"package at {pkg}. Pass sample_config= explicitly."
    )


def build_config(
    *,
    prefix: str | Path,
    sequence_id: str,
    alignment_file: str | Path,
    sequence_file: str | Path,
    sifts_mapping_table: str | Path | None = None,
    sifts_sequence_db: str | Path | None = None,
    plmc_binary: str | Path,
    jackhmmer_binary: str | Path = "jackhmmer",
    hmmbuild_binary: str | Path = "hmmbuild",
    hmmsearch_binary: str | Path = "hmmsearch",
    hhfilter_binary: str | Path = "hhfilter",
    sample_config: str | Path | None = None,
    first_index: int = 1,
    theta: float = 0.8,
    seqid_filter: float | None = None,
    minimum_sequence_coverage: int = 50,
    minimum_column_coverage: int = 70,
    max_num_structures: int = 10,
    max_num_hits: int = 25,
    distance_cutoff: float = 5.0,
    scoring_model: str = "skewnormal",
    run_compare: bool = True,
    run_mutate: bool = True,
    cpu: int = 2,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an EVcouplings config for align(existing) -> couplings -> compare.

    Starts from EVcouplings' own sample monomer config so every key its
    stages validate is present, then overrides the ones this pipeline cares
    about. See :func:`find_sample_config` for why.

    ``scoring_model`` defaults to ``"skewnormal"`` rather than the sample
    config's ``"logistic_regression"``; see the comment at the override for
    why the latter breaks on current scikit-learn.

    The filter defaults matter more than they look on a ColabFold alignment.
    ``seqid_filter`` removes near-duplicates and the coverage thresholds drop
    fragments and poorly covered columns; on a nofilter alignment of ~10^6
    sequences they are what keeps plmc tractable, since its cost scales with
    (sequences) x (length)^2.

    All five tool binaries must be resolvable. Prefer absolute paths: bare
    names depend on whatever module happens to be loaded in the running
    shell, which is a difference between a login session and a batch job.
    """
    from evcouplings.utils.config import read_config_file

    config: dict[str, Any] = read_config_file(str(find_sample_config(sample_config)))

    config["pipeline"] = "protein_monomer"
    config["stages"] = ["align", "couplings"]
    if run_compare:
        config["stages"].append("compare")
    if run_mutate:
        config["stages"].append("mutate")

    # compare is the only stage that needs SIFTS, and the only one that
    # fetches structures. A run that only wants mutation effects -- the
    # evolutionary axis of the deconvolution -- can skip it entirely, which
    # also removes the network dependency.
    if run_compare and (sifts_mapping_table is None or sifts_sequence_db is None):
        raise ValueError(
            "the compare stage needs sifts_mapping_table and sifts_sequence_db; "
            "pass run_compare=False if you only need couplings and mutation effects"
        )

    config["global"].update(
        prefix=str(prefix),
        sequence_id=sequence_id,
        sequence_file=str(sequence_file),
        region=None,
        theta=theta,
        cpu=cpu,
    )

    config["align"].update(
        protocol="existing",
        input_alignment=str(alignment_file),
        first_index=first_index,
        extract_annotation=False,
        seqid_filter=seqid_filter,
        minimum_sequence_coverage=minimum_sequence_coverage,
        minimum_column_coverage=minimum_column_coverage,
    )

    # scoring_model produces the `probability` column that dualde.routing
    # thresholds on. "skewnormal" is EVcouplings' own default fallback and a
    # pure mixture model. The sample config asks for "logistic_regression",
    # whose saved parameters (scoring_models/logistic_regression_all.yml)
    # include multi_class, removed from sklearn's LogisticRegression in 1.7 --
    # so it raises TypeError against a current sklearn.
    config["couplings"].update(
        protocol="standard", reuse_ecs=True, scoring_model=scoring_model
    )

    if run_compare:
        config["compare"].update(
            protocol="standard",
            by_alignment=True,
            pdb_ids=None,
            max_num_structures=max_num_structures,
            max_num_hits=max_num_hits,
            distance_cutoff=distance_cutoff,
            # no local PDB mirror: structures come from RCSB on demand
            pdb_mmtf_dir=None,
        )

    # The mutate stage supplies the evolutionary axis of the deconvolution.
    # With mutation_dataset_file left empty it still writes the full single
    # mutant matrix (<prefix>_single_mutant_matrix.csv) carrying
    # prediction_epistatic and prediction_independent, with wild type at 0 --
    # the same reference point SPURS uses, which is what lets the two be
    # compared without a DMS to calibrate against.
    # Note for anyone calling the mutate protocol directly rather than
    # through run_couplings(): evcouplings/mutate/protocol.py reaches for
    # evcouplings.visualize.mutations behind a bare `import evcouplings`,
    # which raises AttributeError unless something has already imported a
    # visualize submodule. Going through evcouplings.utils.pipeline.execute
    # (as run_couplings does) is always safe, because that module imports
    # every stage protocol up front -- true even for stages=["mutate"].
    if run_mutate:
        config["mutate"].update(protocol="standard", mutation_dataset_file=None)

    # Null these rather than leaving them unset: the shipped sample config
    # fills them with placeholder paths from whoever built it, and a stale
    # path that happens to exist is worse than no path at all.
    config["databases"].update(
        pdb_mmtf_dir=None,
        sifts_mapping_table=(
            str(sifts_mapping_table) if sifts_mapping_table is not None else None
        ),
        sifts_sequence_db=(
            str(sifts_sequence_db) if sifts_sequence_db is not None else None
        ),
    )

    config["tools"].update(
        plmc=str(plmc_binary),
        jackhmmer=str(jackhmmer_binary),
        hmmbuild=str(hmmbuild_binary),
        hmmsearch=str(hmmsearch_binary),
        hhfilter=str(hhfilter_binary),
    )

    config.setdefault("management", {})["job_name"] = Path(str(prefix)).name

    if extra:
        for section, values in extra.items():
            if isinstance(values, dict):
                config.setdefault(section, {}).update(values)
            else:
                config[section] = values

    return config


def run_couplings(config: dict[str, Any], logger: Callable[[str], None] = print) -> dict:
    """Run an EVcouplings config through to the compare stage.

    This is the expensive call: plmc dominates, and on a long protein with a
    deep alignment it wants real cores and memory. Run it on a compute node,
    not on a login session.
    """
    try:
        from evcouplings.utils.pipeline import execute
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "evcouplings is required. Install it, or point the pipeline at "
            "an existing CouplingScoresCompared_all.csv instead."
        ) from exc

    logger(f"[couplings] running stages {config['stages']} -> {config['global']['prefix']}")
    outcfg = execute(**config)
    logger("[couplings] done")
    return outcfg


def read_mutation_matrix(
    path: str | Path,
    *,
    evo_col: str = "prediction_epistatic",
) -> "pd.DataFrame":
    """Load the mutate stage's single mutant matrix.

    EVcouplings writes ``<prefix>_single_mutant_matrix.csv`` with columns
    ``segment, mutant, pos, wt, subs, frequency, column_conservation,
    prediction_epistatic, prediction_independent``. Mutants are formatted
    ``A100V``, which is what :func:`dualde.deconvolution.parse_mutant`
    expects, so the table joins straight onto a SPURS scan.

    Both prediction columns are log-odds relative to the wild type, so wild
    type sits at 0 and negative means predicted-deleterious.

    Parameters
    ----------
    path
        Path to the single mutant matrix CSV.
    evo_col
        Which prediction to expose as ``evo``. The epistatic model is the
        one that uses the couplings; ``prediction_independent`` is the
        site-independent baseline and is kept alongside either way.

    Returns
    -------
    pandas.DataFrame
        The table with an added ``evo`` column aliasing ``evo_col``, and
        ``target_pos`` as an integer position.
    """
    import pandas as pd

    df = pd.read_csv(path)
    missing = {"mutant", "pos", "wt", "subs"} - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is not a mutation matrix; missing columns {sorted(missing)}"
        )
    if evo_col not in df.columns:
        raise ValueError(
            f"evo_col '{evo_col}' not in {path}; have "
            f"{[c for c in df.columns if c.startswith('prediction')]}"
        )
    df["evo"] = pd.to_numeric(df[evo_col], errors="coerce")
    # The examples name this column EVmutation, and config.json's score_col
    # follows the "{evo}_{stability}_model" convention the deconvolution
    # builds from it. Aliasing here means a generated run and a shipped
    # example agree on column names without special-casing either.
    df["EVmutation"] = df["evo"]
    df["target_pos"] = pd.to_numeric(df["pos"], errors="coerce").astype("Int64")
    return df


def filter_a3m_diversity(
    a3m_path: str | Path,
    out_path: str | Path,
    *,
    diff: int = 25_000,
    max_seq_id: float = 0.99,
    min_coverage: float = 0.0,
    warn_above: int = 100_000,
    mmseqs_binary: str = "mmseqs",
    logger: Callable[[str], None] = print,
) -> tuple[int, int]:
    """Reduce an a3m to its most diverse subset, keeping the query first.

    Why this exists: EVcouplings weights each sequence by how many others sit
    within ``theta`` identity of it, and that comparison is O(N^2 * L). At the
    ~10^5-10^6 sequences an unfiltered ColabFold search returns, the weighting
    alone dominates everything else in the pipeline, so depth has to come down
    before fitting. Taking the first N sequences would bias the sample toward
    close homologues, which is exactly the diversity the coupling model needs.

    Uses ``mmseqs filtera3m`` rather than ``hhfilter``: EVcouplings' own
    ``seqid_filter`` shells out to hhfilter, but the hhfilter in the
    ``fold-bioinf`` module is built for CPU features these nodes do not have
    and dies with SIGILL. mmseqs implements the same diversity filter.

    Parameters
    ----------
    diff
        Target depth. mmseqs keeps at least this many sequences per alignment
        block, so the output is approximately, not exactly, this many.
    max_seq_id
        Drop sequences more identical than this to one already kept.
    min_coverage
        Drop sequences covering less than this fraction of the query. Left at
        0 by default because EVcouplings applies its own
        ``minimum_sequence_coverage`` afterwards.
    warn_above
        Warn if the filtered alignment is still deeper than this. ``diff`` is
        a floor per alignment block rather than a total, so the result
        overshoots it -- by 1.6-1.9x on the targets measured so far -- and a
        very deep input can still come out large. Past about 100k sequences
        the O(N^2) reweighting stops being worth waiting for, so this is the
        point at which a human should look rather than the job quietly
        running for days.

    Returns
    -------
    tuple[int, int]
        Sequence counts before and after.
    """
    import shutil
    import subprocess

    a3m_path, out_path = Path(a3m_path), Path(out_path)
    if not a3m_path.is_file():
        raise FileNotFoundError(a3m_path)
    binary = shutil.which(mmseqs_binary) or mmseqs_binary
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _count(p: Path) -> int:
        n = 0
        with open(p, "rb") as fh:
            for line in fh:
                n += line.startswith(b">")
        return n

    n_before = _count(a3m_path)
    tmp = out_path.with_suffix(out_path.suffix + ".partial")
    cmd = [
        str(binary), "filtera3m", str(a3m_path), str(tmp),
        "--diff", str(int(diff)),
        "--max-seq-id", str(float(max_seq_id)),
        "-v", "1",
    ]
    if min_coverage:
        cmd += ["--cov", str(float(min_coverage))]

    logger(f"[couplings] filtering {a3m_path.name}: {n_before:,} sequences -> ~{diff:,}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"mmseqs filtera3m failed: could not run '{binary}' ({exc}). "
            "mmseqs ships with the evedesign-spurs environment; pass "
            "mmseqs_binary= if it is elsewhere."
        ) from exc
    if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"mmseqs filtera3m failed (rc={proc.returncode}) on {a3m_path}:\n"
            f"{proc.stderr.strip()[-2000:]}"
        )
    tmp.replace(out_path)
    n_after = _count(out_path)
    logger(f"[couplings] kept {n_after:,} of {n_before:,} sequences")
    if warn_above and n_after > warn_above:
        warnings.warn(
            f"{out_path.name} still has {n_after:,} sequences after filtering "
            f"(above {warn_above:,}). Sequence reweighting is O(N^2 * L), so "
            f"this will be roughly {(n_after / warn_above) ** 2:.1f}x the cost "
            f"of a {warn_above:,}-sequence alignment. Lower diff (currently "
            f"{diff:,}) if that is too slow.",
            stacklevel=2,
        )
    return n_before, n_after
