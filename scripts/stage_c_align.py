#!/usr/bin/env python
"""Stage C step 1: regenerate the NUDT15 alignment from its sequence alone.

Runs in the evedesign-spurs environment, which has evedesign (and therefore
the ColabFold API client) but not evcouplings. Step 2 runs the couplings in
evcouplings_env, which is the other way round.

Deliberately uses `use_filter=True`. The benchmark alignments were fetched
with nofilter and reached ~10^6 sequences; for a 164-residue protein that
depth is far beyond what the Potts fit needs and would make plmc the whole
cost of the experiment. The point here is to show the pipeline reproduces,
not to maximise depth.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from dualde.align import count_a3m_sequences, run_colabfold_msa  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--name", default="NUDT15_HUMAN")
    ap.add_argument(
        "--fasta",
        type=Path,
        default=REPO / "examples" / "NUDT15_HUMAN" / "NUDT15_HUMAN.fasta",
    )
    ap.add_argument("--nofilter", action="store_true", help="request the deeper unfiltered MSA")
    args = ap.parse_args()

    seq = "".join(
        line.strip()
        for line in args.fasta.read_text().splitlines()
        if not line.startswith(">")
    )
    print(f"[stage-c] {args.name}: {len(seq)} residues from {args.fasta}", flush=True)

    msa_dir = args.run_dir / "msa"
    result = run_colabfold_msa(
        [(args.name, seq)],
        msa_dir,
        chunk_size=1,
        use_filter=not args.nofilter,
        logger=lambda m: print(m, flush=True),
    )
    result.raise_if_incomplete()

    a3m = msa_dir / f"{args.name}.a3m"
    print(f"[stage-c] wrote {a3m} ({count_a3m_sequences(a3m)} sequences)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
