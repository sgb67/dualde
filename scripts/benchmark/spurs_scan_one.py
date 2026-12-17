#!/usr/bin/env python
"""Run a SPURS single-mutation scan for one benchmark target, on GPU.

One LSF array task per target. Reads only local files -- the structures were
fetched by prepare_spurs_inputs.py on a node that has the internet.

Output: <out-dir>/<uniprot>_spurs.csv, long form, columns
mutant, spurs, wt, subs, uniprot_position[, pdb_position].

SIGN CONVENTION: negate_ddg stays False, so `spurs` is the RAW ddG, which is
destabilising-positive. dualde flips it to neg_spurs (stabilising-positive)
at merge time. Do not flip it twice.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sequences", required=True, help="targets.fasta")
    # Default to LSB_JOBINDEX rather than requiring the submitter to
    # interpolate it. bsub takes its command as direct argv with no
    # shell, so a literal "$LSB_JOBINDEX" in the command line arrives
    # unexpanded and argparse rejects it -- silently costing a whole
    # array before anyone notices.
    ap.add_argument("--index", type=int,
                    default=int(os.environ.get("LSB_JOBINDEX", 0) or 0),
                    help="1-based manifest row; defaults to $LSB_JOBINDEX")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sifts", required=True)
    ap.add_argument("--cache-dir", default=None, help="SPURS weight cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.index < 1:
        print("no --index given and LSB_JOBINDEX is unset or 0; "
              "pass --index N for a single target", file=sys.stderr)
        return 2

    import pandas as pd

    man = pd.read_csv(args.manifest)
    if not 1 <= args.index <= len(man):
        print(f"index {args.index} outside 1..{len(man)}", file=sys.stderr)
        return 2
    row = man.iloc[args.index - 1]

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    # Named per chain: a target split across two chains contributes two rows
    # to the manifest, and a single <acc>_spurs.csv would have them overwrite
    # one another. merge_spurs_scans.py concatenates them afterwards.
    out_csv = out_dir / f"{row.uniprot}_{row.chain}_spurs.csv"
    if out_csv.is_file() and out_csv.stat().st_size > 0 and not args.overwrite:
        print(f"{row.uniprot}: already done ({out_csv}), skipping")
        return 0

    seq, acc = None, None
    for line in Path(args.sequences).read_text().splitlines():
        if line.startswith(">"):
            acc = line[1:].split()[0].split("|")[-1]
            if acc == row.uniprot:
                seq = ""
        elif seq is not None and acc == row.uniprot:
            seq += line.strip()
        elif seq is not None:
            break
    if not seq:
        print(f"{row.uniprot}: no sequence found", file=sys.stderr)
        return 1

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable -- is this a GPU node, and did "
              "bsub reserve a card with -gpu?", file=sys.stderr)
        return 3
    if args.device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    from dualde.stability import run_spurs_scan

    print(f"[{args.index}/{len(man)}] {row.uniprot}  pdb={row.pdb} chain={row.chain} "
          f"L={row.seq_len}")
    scan = run_spurs_scan(
        sequence=seq,
        pdb_id=str(row.pdb),
        chain=str(row.chain),
        uniprot_id=str(row.uniprot),
        pdb_path=str(row.pdb_path),
        sifts_table=args.sifts,
        out_csv=out_csv,
        cache_dir=args.cache_dir,
        negate_ddg=False,          # raw ddG; dualde negates at merge time
        device=args.device,
    )
    print(f"done: {scan.n_mutants} substitutions at {scan.n_positions} positions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
