#!/usr/bin/env python
"""Build the SPURS worklist: resolve a chain per target and fetch its structure.

Run this on farm22, NOT on cub22. It needs the internet (it downloads PDB
entries from RCSB) and the GPU nodes may not have it. The GPU job then reads
only local files.

Writes:
    manifest.csv   one row per target: uniprot, pdb, chain, pdb_path, seq_len
    pdb/<id>.pdb   the structures

A target is skipped, with a reason, rather than aborting the run -- 109
targets should not be held up by one bad entry.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RCSB = "https://files.rcsb.org/download/{pdb}.pdb"
# Deliberately generic: this identifies the client, not the user.
UA = "dualde-benchmark/0.1"


#: A second chain is only worth scanning if it reaches UniProt positions the
#: first does not. Homomers repeat the same range on every chain, differing by
#: a residue or two at the resolved boundaries; that is jitter, not coverage.
MIN_EXTRA_RESIDUES = 20


def pick_chains(sifts: pd.DataFrame, pdb: str, uniprot: str) -> list[tuple[str, int]]:
    """Chains of `pdb` needed to cover `uniprot`, largest first.

    Usually one. Some entries split a single UniProt across two chains -- a
    caspase's large and small subunit, say -- and SPURS models one chain at a
    time, so covering the protein means scanning each and concatenating. Only
    chains contributing at least MIN_EXTRA_RESIDUES new positions are
    returned, so homomeric copies do not produce duplicate scans.
    """
    m = sifts[(sifts.pdb_id == pdb.lower()) & (sifts.uniprot_ac == uniprot)]
    if m.empty:
        return []

    covered: dict[str, set[int]] = {}
    for _, r in m.iterrows():
        covered.setdefault(str(r.pdb_chain), set()).update(
            range(int(r.uniprot_start), int(r.uniprot_end) + 1)
        )

    chosen: list[tuple[str, int]] = []
    seen: set[int] = set()
    for chain, positions in sorted(covered.items(), key=lambda kv: -len(kv[1])):
        new = positions - seen
        if not chosen or len(new) >= MIN_EXTRA_RESIDUES:
            chosen.append((chain, len(positions)))
            seen |= positions
    return chosen


def fetch_pdb(pdb: str, dest: Path) -> Path | None:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(RCSB.format(pdb=pdb.upper()), headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except Exception as exc:                      # noqa: BLE001
        print(f"  download failed: {exc}", file=sys.stderr)
        return None
    if not data.startswith(b"HEADER") and b"ATOM" not in data[:4096]:
        print("  response does not look like a PDB file", file=sys.stderr)
        return None
    tmp = dest.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", required=True, help="benchmark_targets.csv")
    ap.add_argument("--sequences", required=True, help="targets.fasta")
    ap.add_argument("--sifts", required=True, help="sifts csv (pdb_id,pdb_chain,uniprot_ac,...)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "pdb").mkdir(parents=True, exist_ok=True)

    targets = pd.read_csv(args.targets)
    sifts = pd.read_csv(args.sifts)
    sifts["pdb_id"] = sifts.pdb_id.astype(str).str.lower()

    seqs: dict[str, str] = {}
    acc = None
    for line in Path(args.sequences).read_text().splitlines():
        if line.startswith(">"):
            acc = line[1:].split()[0].split("|")[-1]
            seqs[acc] = ""
        elif acc:
            seqs[acc] += line.strip()

    rows, skipped = [], []
    for _, t in targets.iterrows():
        up, pdb = str(t.uniprot), str(t.pdb)
        print(f"{up} / {pdb}")
        seq = seqs.get(up)
        if not seq:
            skipped.append((up, pdb, "no sequence in fasta")); continue
        chains = pick_chains(sifts, pdb, up)
        if not chains:
            skipped.append((up, pdb, "no SIFTS row for (pdb, uniprot)")); continue
        path = fetch_pdb(pdb, out / "pdb" / f"{pdb.lower()}.pdb")
        if path is None:
            skipped.append((up, pdb, "structure download failed")); continue
        if len(chains) > 1:
            print(f"  split across {len(chains)} chains: "
                  f"{', '.join(c for c, _ in chains)}")
        for chain, cover in chains:
            rows.append({
                "uniprot": up, "pdb": pdb.lower(), "chain": chain,
                "pdb_path": str(path.resolve()), "seq_len": len(seq),
                "sifts_covered": cover,
            })

    man = out / "manifest.csv"
    pd.DataFrame(rows).to_csv(man, index=False)
    print(f"\n{len(rows)} usable targets -> {man}")
    if skipped:
        sk = out / "skipped.csv"
        pd.DataFrame(skipped, columns=["uniprot", "pdb", "reason"]).to_csv(sk, index=False)
        print(f"{len(skipped)} skipped -> {sk}")
        for r in skipped:
            print(f"  {r[0]} {r[1]}: {r[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
