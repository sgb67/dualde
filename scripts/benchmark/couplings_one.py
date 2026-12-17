#!/usr/bin/env python
"""Fit a couplings model and predict all single mutants, for one target.

The benchmark only needs the deconvolution, so this runs EVcouplings with
stages align -> couplings -> mutate and SKIPS compare. That drops the SIFTS
dependency, the structure downloads and the network, and saves roughly half
the wall time. The one thing compare provides that this does not is the
`dist` column, which only routing uses.

Three steps:
  1. reduce the alignment to its most diverse --diff sequences (mmseqs);
  2. convert the a3m to the fixed-width focus alignment EVcouplings reads;
  3. run EVcouplings.

Output: <run-dir>/<acc>/mutate/<acc>_single_mutant_matrix.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", required=True, help="benchmark_targets.csv")
    ap.add_argument("--msa-dir", required=True)
    ap.add_argument("--sequences", required=True, help="targets.fasta")
    ap.add_argument("--run-dir", required=True)
    # Default to LSB_JOBINDEX rather than requiring the submitter to
    # interpolate it. bsub takes its command as direct argv with no
    # shell, so a literal "$LSB_JOBINDEX" in the command line arrives
    # unexpanded and argparse rejects it -- silently costing a whole
    # array before anyone notices.
    ap.add_argument("--index", type=int,
                    default=int(os.environ.get("LSB_JOBINDEX", 0) or 0),
                    help="1-based manifest row; defaults to $LSB_JOBINDEX")
    ap.add_argument("--diff", type=int, default=25_000, help="target alignment depth")
    ap.add_argument("--max-depth", type=int, default=100_000,
                    help="flag and stop if the FILTERED alignment is still "
                         "deeper than this (0 disables)")
    ap.add_argument("--plmc", required=True)
    ap.add_argument("--mmseqs", default="mmseqs")
    ap.add_argument("--cpu", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 4)))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.index < 1:
        print("no --index given and LSB_JOBINDEX is unset or 0; "
              "pass --index N for a single target", file=sys.stderr)
        return 2

    import pandas as pd

    targets = pd.read_csv(args.targets)
    if not 1 <= args.index <= len(targets):
        print(f"index {args.index} outside 1..{len(targets)}", file=sys.stderr)
        return 2
    acc = str(targets.iloc[args.index - 1].uniprot)

    run_dir = Path(args.run_dir) / acc
    run_dir.mkdir(parents=True, exist_ok=True)
    matrix = run_dir / "mutate" / f"{acc}_single_mutant_matrix.csv"
    if matrix.is_file() and matrix.stat().st_size > 0 and not args.overwrite:
        print(f"{acc}: already done ({matrix})")
        return 0

    a3m = Path(args.msa_dir) / f"{acc}_colabfold.a3m"
    if not a3m.is_file():
        print(f"{acc}: no alignment at {a3m}", file=sys.stderr)
        return 1

    seq, cur = None, None
    for line in Path(args.sequences).read_text().splitlines():
        if line.startswith(">"):
            cur = line[1:].split()[0].split("|")[-1]
            if cur == acc:
                seq = ""
        elif seq is not None and cur == acc:
            seq += line.strip()
        elif seq is not None:
            break
    if not seq:
        print(f"{acc}: no sequence", file=sys.stderr)
        return 1

    from dualde.couplings import (
        a3m_to_focus_alignment,
        build_config,
        filter_a3m_diversity,
        run_couplings,
    )

    # 1. depth reduction -- without this the O(N^2 * L) reweighting dominates
    filtered = run_dir / f"{acc}_diff{args.diff}.a3m"
    if not filtered.is_file() or args.overwrite:
        filter_a3m_diversity(a3m, filtered, diff=args.diff,
                             mmseqs_binary=args.mmseqs,
                             warn_above=args.max_depth or 0)

    # Stop rather than start a fit that will not finish. EVcouplings weights
    # each sequence against every other, so cost grows with the SQUARE of
    # depth: at 4x the limit the reweighting alone is 16x. A flagged target
    # is a decision for a human -- lower --diff, or drop it -- not something
    # to discover from an array task still running next week.
    n_filtered = sum(1 for line in open(filtered, "rb") if line.startswith(b">"))
    if args.max_depth and n_filtered > args.max_depth:
        flag = run_dir / "TOO_DEEP"
        flag.write_text(
            f"{acc}: {n_filtered} sequences after --diff {args.diff}, "
            f"above --max-depth {args.max_depth}\n"
        )
        print(f"FLAG {acc}: {n_filtered:,} sequences after filtering, above "
              f"--max-depth {args.max_depth:,}. Reweighting is O(N^2 * L), so "
              f"this is ~{(n_filtered/args.max_depth)**2:.1f}x the cost of the "
              f"limit. Re-run with a smaller --diff, or raise --max-depth to "
              f"accept it.", file=sys.stderr)
        return 3

    # 2. a3m -> fixed-width focus alignment
    focus = run_dir / f"{acc}_focus.fasta"
    stats = a3m_to_focus_alignment(filtered, focus, query_id=acc)
    print(f"{acc}: focus alignment {stats.n_written:,} sequences at L={stats.length}")

    fasta = run_dir / f"{acc}.fasta"
    fasta.write_text(f">{acc}\n{seq}\n")

    # 3. EVcouplings, without compare
    config = build_config(
        prefix=str(run_dir / acc),
        sequence_id=acc,
        alignment_file=focus,
        sequence_file=fasta,
        plmc_binary=args.plmc,
        run_compare=False,     # benchmark needs mutation effects, not structures
        run_mutate=True,
        cpu=args.cpu,
    )
    run_couplings(config)

    if not matrix.is_file():
        hits = sorted(run_dir.glob("**/*_single_mutant_matrix.csv"))
        if not hits:
            print(f"{acc}: EVcouplings finished but wrote no mutation matrix",
                  file=sys.stderr)
            return 1
        matrix = hits[0]
    n = sum(1 for _ in open(matrix)) - 1
    print(f"{acc}: {n:,} single mutants -> {matrix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
