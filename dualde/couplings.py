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
from pathlib import Path
from typing import Any, Callable, Iterator

__all__ = [
    "A3MStats",
    "a3m_to_focus_alignment",
    "build_config",
    "iter_a3m",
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
        Optional hard cap, applied after conversion in file order. A blunt
        instrument -- prefer EVcouplings' identity and coverage filters,
        which choose *which* sequences to drop rather than truncating.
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


def build_config(
    *,
    prefix: str | Path,
    sequence_id: str,
    alignment_file: str | Path,
    sequence_file: str | Path,
    sifts_mapping_table: str | Path,
    sifts_sequence_db: str | Path,
    plmc_binary: str | Path,
    jackhmmer_binary: str | Path = "jackhmmer",
    hmmbuild_binary: str | Path = "hmmbuild",
    hmmsearch_binary: str | Path = "hmmsearch",
    first_index: int = 1,
    theta: float = 0.8,
    lambda_h: float = 1e-2,
    lambda_J_times_Lq: float = 16.0,
    scale_lambda_J: bool = True,
    seqid_filter: float | None = 95.0,
    minimum_sequence_coverage: int = 50,
    minimum_column_coverage: int = 70,
    max_num_structures: int = 10,
    max_num_hits: int = 25,
    distance_cutoff: float = 5.0,
    cpu: int = 2,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an EVcouplings config for align(existing) -> couplings -> compare.

    The filter defaults matter more than they look. ``seqid_filter=95``
    removes near-duplicate sequences, and the coverage thresholds drop
    fragments and poorly covered columns; together they are what makes a
    10^6-sequence ColabFold alignment tractable for plmc. Pass
    ``seqid_filter=None`` to keep everything, and expect the fit to become
    very expensive.

    ``lambda_J_times_Lq`` follows the EVcouplings convention of scaling the
    coupling regularisation by (L-1)(q-1); leave ``scale_lambda_J`` True
    unless you know you want a raw lambda.
    """
    prefix = str(prefix)
    config: dict[str, Any] = {
        "pipeline": "protein_monomer",
        "stages": ["align", "couplings", "compare"],
        "global": {
            "prefix": prefix,
            "sequence_id": sequence_id,
            "sequence_file": str(sequence_file),
            "region": None,
            "theta": theta,
            "cpu": cpu,
        },
    }

    config["align"] = {
        "protocol": "existing",
        "input_alignment": str(alignment_file),
        "first_index": first_index,
        "extract_annotation": False,
        "compute_num_effective_seqs": True,
        "seqid_filter": seqid_filter,
        "minimum_sequence_coverage": minimum_sequence_coverage,
        "minimum_column_coverage": minimum_column_coverage,
    }

    config["couplings"] = {
        "protocol": "standard",
        "iterations": 100,
        "lambda_h": lambda_h,
        "lambda_J": lambda_J_times_Lq,
        "lambda_J_times_Lq": scale_lambda_J,
        "lambda_group": None,
        "scale_clusters": None,
        "alphabet": None,
        "ignore_gaps": False,
        "reuse_ecs": True,
        "min_sequence_distance": 6,
    }

    config["compare"] = {
        "protocol": "standard",
        "by_alignment": True,
        "pdb_ids": None,
        "compare_multimer": True,
        "max_num_structures": max_num_structures,
        "max_num_hits": max_num_hits,
        "alignment_min_overlap": 20,
        "use_bitscores": True,
        "domain_threshold": 0.1,
        "sequence_threshold": 0.1,
        "atom_filter": None,
        "distance_cutoff": distance_cutoff,
        "min_sequence_distance": 6,
        "plot_probability_cutoffs": [0.90, 0.99],
        "plot_lowest_count": 0.05,
        "plot_highest_count": 1.0,
        "plot_increase": 0.05,
        "boundaries": "union",
        "draw_secondary_structure": True,
        "scale_sizes": True,
    }

    config["databases"] = {
        "sifts_mapping_table": str(sifts_mapping_table),
        "sifts_sequence_db": str(sifts_sequence_db),
        "pdb_mmtf_dir": None,
        "sequence_download_url": "http://rest.uniprot.org/uniprot/{}.fasta",
    }

    config["tools"] = {
        "plmc": str(plmc_binary),
        "jackhmmer": str(jackhmmer_binary),
        "hmmbuild": str(hmmbuild_binary),
        "hmmsearch": str(hmmsearch_binary),
    }

    config["management"] = {"job_name": Path(prefix).name}

    if extra:
        for section, values in extra.items():
            config.setdefault(section, {})
            if isinstance(values, dict):
                config[section].update(values)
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
