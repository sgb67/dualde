#!/usr/bin/env python
"""Concatenate per-chain SPURS scans into one table per target.

Most targets have a single chain and this is a rename. A few PDB entries
split one UniProt across two chains -- a caspase's large and small subunit,
for instance -- and SPURS models one chain at a time, so each was scanned
separately. Their UniProt ranges are disjoint by construction (see
pick_chains in prepare_spurs_inputs.py), so concatenating is well defined;
this checks that rather than assuming it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--scan-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    scan_dir, out_dir = Path(args.scan_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_done = n_missing = n_merged = 0
    for acc, grp in man.groupby("uniprot"):
        parts, missing = [], []
        for _, r in grp.iterrows():
            f = scan_dir / f"{acc}_{r.chain}_spurs.csv"
            if f.is_file() and f.stat().st_size:
                parts.append((f, str(r.chain)))
            else:
                missing.append(f)
        if missing:
            print(f"{acc}: missing {len(missing)} of {len(grp)} chain scans "
                  f"({', '.join(m.name for m in missing)})")
            n_missing += 1
            if not parts:
                continue

        frames = []
        for f, chain in parts:
            df = pd.read_csv(f)
            df["chain"] = chain
            frames.append(df)
        merged = pd.concat(frames, ignore_index=True)

        # Overlap means ONE POSITION scored on TWO CHAINS -- not a position
        # appearing repeatedly, which every position does, once per
        # substitution. Counting rows instead of chains flags all 241
        # positions of a clean two-chain merge.
        if len(frames) > 1:
            n_chains = merged.groupby("uniprot_position")["chain"].nunique()
            overlap = sorted(n_chains[n_chains > 1].index)
            if overlap:
                # Disjoint ranges are the premise of merging; say so if
                # violated rather than silently keeping one of two values.
                print(f"{acc}: WARNING {len(overlap)} positions scored on "
                      f"more than one chain, e.g. {overlap[:5]}; keeping the "
                      f"first")
                merged = merged.drop_duplicates(subset=["mutant"], keep="first")

        merged = merged.sort_values(["uniprot_position", "subs"])
        merged.drop(columns=["chain"]).to_csv(out_dir / f"{acc}_spurs.csv",
                                              index=False)
        n_done += 1
        if len(parts) > 1:
            n_merged += 1
            print(f"{acc}: merged {len(parts)} chains -> {len(merged):,} substitutions "
                  f"at {merged.uniprot_position.nunique()} positions")

    print(f"\n{n_done} targets written to {out_dir} ({n_merged} from multiple chains)")
    if n_missing:
        print(f"{n_missing} targets had missing chain scans")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
