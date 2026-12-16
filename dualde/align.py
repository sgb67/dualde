"""Multiple sequence alignments from the ColabFold MMseqs2 API.

The alignment is the first stage of the pipeline: a query sequence in, an
a3m out, deep enough to fit a Potts model against.

WHY THE SERVER. Building the alignments locally needs ColabFold's clustered
UniRef30 databases, because the depth comes from searching cluster
representatives and then expanding each hit into all its UniRef100 members.
A flat UniRef FASTA cannot substitute. The public API runs ColabFold's own
pipeline against the real database.

WHY CHUNKS. The server caps a single ticket at one hour of wall clock and
returns status ERROR when it is exceeded; the ColabFold client reports that
as a misleading "confirm your input is a valid protein sequence". Nothing is
written until a ticket closes, so one oversized ticket loses the whole hour.
Measured: 109 targets in one ticket hit the cap, while chunks of 10 took
13-28 minutes each. :func:`run_colabfold_msa` therefore submits chunks
sequentially -- never more than one ticket open at a time, which is also the
polite way to use a free shared service -- and writes each chunk's output as
it lands, so a late failure cannot cost the earlier ones.

THE QUERY SEQUENCE LEAVES THE MACHINE. Only the sequence: ``run_mmseqs2``
rewrites headers to ``101, 102, ...`` before submitting, so names, filenames
and dataset never go anywhere. That rewriting is also why record 1 of the
returned a3m is ``>101`` rather than an accession -- see
:func:`dualde.couplings.a3m_to_focus_alignment`, which must restore a real
identifier before EVcouplings can use the alignment.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

__all__ = [
    "MSAResult",
    "count_a3m_sequences",
    "read_fasta_records",
    "run_colabfold_msa",
]

#: Default targets per API ticket. Ten fits comfortably inside the server's
#: one-hour cap with margin for a chunk of unusually deep queries.
DEFAULT_CHUNK_SIZE = 10

#: Seconds to wait between tickets. Not a rate limit, just manners.
DEFAULT_PAUSE_SECONDS = 20

DEFAULT_HOST_URL = "https://api.colabfold.com"

#: Sent as User-Agent. Deliberately generic: it must not carry a username,
#: an email address or a project name to a third-party service.
DEFAULT_USER_AGENT = "dualde-msa/0.1"


@dataclass
class MSAResult:
    """Outcome of one :func:`run_colabfold_msa` call."""

    built: dict[str, Path] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    failed_chunks: list[str] = field(default_factory=list)

    @property
    def n_built(self) -> int:
        return len(self.built)

    def raise_if_incomplete(self) -> None:
        """Raise if any chunk failed, after the successful ones are saved."""
        if self.failed_chunks:
            raise RuntimeError(
                f"{len(self.failed_chunks)} MSA chunk(s) failed: "
                f"{', '.join(self.failed_chunks)}. Alignments that did "
                f"succeed are on disk; re-running skips them."
            )


def read_fasta_records(path: str | Path) -> list[tuple[str, str]]:
    """Read a FASTA file as ``[(name, sequence), ...]``.

    ``name`` is the first whitespace-delimited token of the header.
    """
    records: list[tuple[str, str]] = []
    name: str | None = None
    chunks: list[str] = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(chunks)))
                name = line[1:].split()[0] if len(line) > 1 else ""
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def count_a3m_sequences(path: str | Path) -> int:
    """Number of records in an a3m, counted without loading the file.

    These alignments reach hundreds of MB, so this streams rather than
    reading the text in one go.
    """
    n = 0
    with open(path, "rb") as handle:
        for line in handle:
            if line.startswith(b">"):
                n += 1
    return n


def _chunk(items: Sequence, size: int) -> Iterable[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _load_run_mmseqs2() -> Callable:
    """Import evedesign's ColabFold API client, with a usable error."""
    try:
        from evedesign.tools.mmseqs2 import run_mmseqs2
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "evedesign is required for MSA generation. Install the extra "
            "with `pip install -e '.[evo]'`, or supply alignments yourself "
            "and start the pipeline from dualde.couplings."
        ) from exc
    return run_mmseqs2


def run_colabfold_msa(
    queries: Sequence[tuple[str, str]],
    out_dir: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    use_filter: bool = False,
    use_env: bool = False,
    host_url: str = DEFAULT_HOST_URL,
    user_agent: str = DEFAULT_USER_AGENT,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
    overwrite: bool = False,
    scratch_dir: str | Path | None = None,
    logger: Callable[[str], None] = print,
) -> MSAResult:
    """Fetch one a3m per query from the ColabFold MMseqs2 API.

    Parameters
    ----------
    queries
        ``[(name, sequence), ...]``. ``name`` becomes the output stem and
        must be filesystem-safe; it is never sent to the server.
    out_dir
        Written as ``<name>.a3m`` plus a ``<name>.json`` provenance sidecar.
    chunk_size
        Queries per API ticket. See the module docstring on the one-hour cap.
    use_filter
        ``False`` (the default) requests mode ``nofilter``, which disables
        post-search filtering and returns far deeper alignments. Potts-model
        fitting wants that depth, but note it also makes the a3m files large
        and means the alignment needs its own identity/coverage filtering
        before plmc.
    use_env
        Include the environmental database. ``False`` keeps the alignment
        UniRef-only, which is what the couplings stage expects.
    overwrite
        By default a query whose ``.a3m`` already exists is skipped, which
        is what makes an interrupted run resumable.

    Returns
    -------
    MSAResult
        Successful chunks are saved even when others fail; inspect
        ``failed_chunks`` or call ``raise_if_incomplete()``.
    """
    run_mmseqs2 = _load_run_mmseqs2()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(scratch_dir) if scratch_dir else out_dir / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    for name, _ in queries:
        if name in seen:
            raise ValueError(f"duplicate query name: {name!r}")
        seen.add(name)

    result = MSAResult()
    pending: list[tuple[str, str]] = []
    for name, seq in queries:
        if not overwrite and (out_dir / f"{name}.a3m").is_file():
            result.skipped.append(name)
            continue
        pending.append((name, seq))

    if result.skipped:
        logger(f"[align] {len(result.skipped)} already built, skipping")
    if not pending:
        logger("[align] nothing to do")
        return result

    chunks = list(_chunk(pending, chunk_size))
    logger(
        f"[align] {len(pending)} target(s) in {len(chunks)} chunk(s) of up to "
        f"{chunk_size}, mode={'filtered' if use_filter else 'nofilter'}"
    )

    for index, chunk in enumerate(chunks):
        tag = f"chunk_{index:02d}"
        names = [n for n, _ in chunk]
        seqs = [s for _, s in chunk]
        started = datetime.now(timezone.utc)
        logger(f"[align] {tag}: {len(chunk)} target(s) -> {', '.join(names)}")

        try:
            a3m_lines = run_mmseqs2(
                seqs,
                str(scratch / tag),
                use_env=use_env,
                use_filter=use_filter,
                use_templates=False,
                host_url=host_url,
                user_agent=user_agent,
            )
        except Exception as exc:  # noqa: BLE001 - one bad chunk must not stop the rest
            logger(f"[align] {tag} FAILED: {type(exc).__name__}: {exc}")
            result.failed_chunks.append(tag)
            continue

        if isinstance(a3m_lines, str):
            a3m_lines = [a3m_lines]
        if len(a3m_lines) != len(chunk):
            logger(
                f"[align] {tag} FAILED: server returned {len(a3m_lines)} "
                f"MSAs for {len(chunk)} queries"
            )
            result.failed_chunks.append(tag)
            continue

        elapsed = (datetime.now(timezone.utc) - started).total_seconds()
        for (name, seq), a3m in zip(chunk, a3m_lines):
            path = _write_a3m(
                out_dir=out_dir,
                name=name,
                query_seq=seq,
                a3m=a3m,
                host_url=host_url,
                use_env=use_env,
                use_filter=use_filter,
                started=started,
                elapsed=elapsed,
            )
            result.built[name] = path
            logger(f"[align]   {name}: {count_a3m_sequences(path)} sequences")

        if pause_seconds and index + 1 < len(chunks):
            time.sleep(pause_seconds)

    logger(
        f"[align] done: {result.n_built} built, {len(result.skipped)} skipped, "
        f"{len(result.failed_chunks)} chunk(s) failed"
    )
    return result


def _write_a3m(
    *,
    out_dir: Path,
    name: str,
    query_seq: str,
    a3m: str,
    host_url: str,
    use_env: bool,
    use_filter: bool,
    started: datetime,
    elapsed: float,
) -> Path:
    """Validate one returned alignment and write it with provenance.

    The check that record 1 is the query at full length is the cheap way to
    catch a scrambled or misaligned return before it becomes a coupling
    model; writing via a temporary file keeps a crash from leaving a
    half-written a3m that a resumed run would then skip.
    """
    lines = a3m.splitlines()
    if len(lines) < 2 or not lines[0].startswith(">"):
        raise ValueError(f"{name}: returned a3m does not start with a header")
    if lines[1].strip() != query_seq:
        raise ValueError(
            f"{name}: record 1 of the returned a3m is not the query "
            f"({len(lines[1].strip())} residues vs {len(query_seq)})"
        )

    dst = out_dir / f"{name}.a3m"
    tmp = dst.with_suffix(".a3m.partial")
    tmp.write_text(a3m)
    tmp.replace(dst)

    (out_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "name": name,
                "format": "a3m",
                "n_sequences": count_a3m_sequences(dst),
                "query_length": len(query_seq),
                "server": host_url,
                "server_mode": "nofilter" if not use_filter else "filtered",
                "use_env": int(use_env),
                "use_filter": int(use_filter),
                "tool": "evedesign.tools.mmseqs2.run_mmseqs2",
                "built": started.isoformat(),
                "chunk_elapsed_seconds": round(elapsed, 1),
                "note": (
                    "Record 1 header is the server's placeholder (>101 style); "
                    "the real identifier is this file's stem. The server "
                    "database cannot be version-pinned and drifts over time, "
                    "so alignments fetched in different runs are not strictly "
                    "comparable."
                ),
            },
            indent=2,
        )
    )
    return dst
