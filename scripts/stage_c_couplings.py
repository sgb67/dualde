#!/usr/bin/env python
"""Stage C step 2: alignment -> coupling graph + homologous structures.

Runs in evcouplings_env. Only needs dualde.couplings, which imports nothing
beyond the standard library at module level, so it works in an environment
without evedesign.

This is the expensive step. plmc cost scales with (sequences) x (length)^2,
and the compare stage additionally jackhmmers the query against the SIFTS
sequence database and downloads the structures it selects.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from dualde.couplings import (  # noqa: E402
    a3m_to_focus_alignment,
    build_config,
    run_couplings,
)

PROJECT = Path("/lustre/scratch125/gengen/projects_v2/sgb_enzyme_design")
DEFAULT_SIFTS_CSV = PROJECT / "sifts_2025-08-06.csv"
DEFAULT_SIFTS_FASTA = PROJECT / "sifts_2025-08-06.fasta"
DEFAULT_PLMC = Path("/software/conda/users/sb79/evcouplings_2/bin/plmc")
# HMMER + hh-suite come from the fold-bioinf softpack module. Resolved to
# absolute paths rather than bare names so the run does not depend on which
# modules happen to be loaded.
SOFTPACK_BIN = Path("/software/hgi/softpack/installs/users/sb79/fold-bioinf/1-scripts")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--name", default="NUDT15_HUMAN")
    ap.add_argument("--sequence-id", default="NUD15_HUMAN")
    ap.add_argument(
        "--fasta",
        type=Path,
        default=REPO / "examples" / "NUDT15_HUMAN" / "NUDT15_HUMAN.fasta",
    )
    ap.add_argument("--sifts-csv", type=Path, default=DEFAULT_SIFTS_CSV)
    ap.add_argument("--sifts-fasta", type=Path, default=DEFAULT_SIFTS_FASTA)
    ap.add_argument("--plmc", type=Path, default=DEFAULT_PLMC)
    ap.add_argument("--softpack-bin", type=Path, default=SOFTPACK_BIN)
    ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument(
        "--seqid-filter",
        type=float,
        default=None,
        help="drop near-duplicates above this %% identity; None keeps all",
    )
    args = ap.parse_args()

    log = lambda m: print(m, flush=True)  # noqa: E731

    # EVcouplings validates the whole tools block before running anything,
    # but only reports the first missing key. Check them all here so a bad
    # environment fails in seconds with the full list.
    tools = {
        "plmc": args.plmc,
        "jackhmmer": args.softpack_bin / "jackhmmer",
        "hmmbuild": args.softpack_bin / "hmmbuild",
        "hmmsearch": args.softpack_bin / "hmmsearch",
        "hhfilter": args.softpack_bin / "hhfilter",
    }
    missing = {k: str(v) for k, v in tools.items() if not Path(v).is_file()}
    if missing:
        raise SystemExit(f"[stage-c] tool binaries not found: {missing}")
    for name, path in tools.items():
        log(f"[stage-c] {name}: {path}")
    for label, path in (("sifts csv", args.sifts_csv), ("sifts fasta", args.sifts_fasta)):
        if not Path(path).is_file():
            raise SystemExit(f"[stage-c] {label} not found: {path}")

    a3m = args.run_dir / "msa" / f"{args.name}.a3m"
    if not a3m.is_file():
        raise SystemExit(f"no alignment at {a3m}; run stage_c_align.py first")

    focus = args.run_dir / "evc" / f"{args.name}_focus.fasta"
    stats = a3m_to_focus_alignment(
        a3m, focus, query_id=args.sequence_id, first_index=1, logger=log
    )
    log(f"[stage-c] focus alignment: {stats.n_written} sequences at L={stats.query_length}")

    config = build_config(
        prefix=str(args.run_dir / "evc" / args.name),
        sequence_id=args.sequence_id,
        alignment_file=focus,
        sequence_file=args.fasta,
        sifts_mapping_table=args.sifts_csv,
        sifts_sequence_db=args.sifts_fasta,
        plmc_binary=tools["plmc"],
        jackhmmer_binary=tools["jackhmmer"],
        hmmbuild_binary=tools["hmmbuild"],
        hmmsearch_binary=tools["hmmsearch"],
        hhfilter_binary=tools["hhfilter"],
        first_index=1,
        seqid_filter=args.seqid_filter,
        cpu=args.cpu,
    )
    (args.run_dir / "evc").mkdir(parents=True, exist_ok=True)
    (args.run_dir / "evc" / "config_used.json").write_text(json.dumps(config, indent=2))

    outcfg = run_couplings(config, logger=log)

    found = sorted(args.run_dir.glob("**/*CouplingScoresCompared_all.csv"))
    log(f"[stage-c] compared-couplings tables: {[str(p) for p in found]}")
    aux = sorted(args.run_dir.glob("**/compare/aux/*"))
    log(f"[stage-c] compare/aux artefacts: {len(aux)}")
    (args.run_dir / "evc" / "outcfg.json").write_text(
        json.dumps({k: str(v) for k, v in outcfg.items()}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
