# Allosteric benchmark: scripts

Scoring 109 allosteric targets with the deconvolution. Routing is not run
here, so the pipeline is `align -> couplings -> mutate` plus a SPURS scan,
and the EVcouplings `compare` stage is skipped entirely (it is the only
stage needing SIFTS or the network, and the only thing it adds is the
`dist` column, which only routing uses).

Two halves, on two clusters.

## Stability (GPU, cub22)

```bash
# 1. farm22: resolve chains, download structures, write the manifest.
#    Needs the internet; the GPU nodes may not have it.
python prepare_spurs_inputs.py \
    --targets  .../data/benchmark_targets.csv \
    --sequences .../seqs/targets.fasta \
    --sifts    .../sifts_2025-08-06.csv \
    --out-dir  .

# 2. cub22 head node: submit the array. Refuses to run elsewhere, because
#    the "training-normal" queue only resolves from cub22.
./submit_spurs_cub22.sh --dry-run
./submit_spurs_cub22.sh

# 3. farm22 or cub22: concatenate the per-chain scans.
python merge_spurs_scans.py --manifest manifest.csv \
    --scan-dir spurs --out-dir spurs_merged
```

The manifest has one row per **chain**, not per target, so it is slightly
longer than the target list (113 rows for 109 targets). Four PDB entries
split a single UniProt across two chains -- a caspase's large and small
subunit, for example -- and SPURS models one chain at a time. Scanning only
the larger chain leaves 48 allosteric residues unscored and two targets
(CASP3, CASP8) with no ground truth at all; scanning both takes allosteric
coverage from 97.6% to 99.7% and leaves no target empty, for four extra
tasks. `merge_spurs_scans.py` puts each target back together and warns if
two chains ever score the same position, which the disjoint ranges should
make impossible.

Sign convention: `negate_ddg` stays False, so `spurs` is the RAW ddG and is
destabilising-positive. dualde flips it to `neg_spurs` when merging. Do not
flip it twice.

## Couplings (CPU, farm22)

```bash
python couplings_one.py --targets ... --msa-dir ... --sequences ... \
    --run-dir runs --plmc /path/to/plmc --diff 25000 --index $LSB_JOBINDEX
```

**Depth has to come down first.** EVcouplings weights every sequence by how
many others lie within `theta` identity of it, which is O(N^2 * L). The
benchmark alignments are unfiltered ColabFold searches with a median depth
of 113k and a maximum of 1.0M, where that one term outweighs everything
else in the pipeline: scaled from the NUDT15 run it comes to roughly 6,300
hours across the 109 targets, against ~44 hours at a 25k cap.

`couplings_one.py` therefore filters each alignment first, via
`dualde.couplings.filter_a3m_diversity` (`mmseqs filtera3m`). Measured on
P27443 (101,380 sequences, L=643):

| `--diff` | sequences kept | time | peak memory |
|---------:|---------------:|-----:|------------:|
| 25,000   | 39,197         | 8.4 min | 0.1 GB |
| 10,000   | 18,710         | 6.2 min | 0.1 GB |

`--diff` is a floor per alignment block rather than a total, so the result
overshoots it by roughly 1.6-1.9x. Budget for that.

Because of that overshoot a very deep input can come out large even after
filtering, so `--max-depth` (100,000 by default) stops the run rather than
starting a fit that will not finish: reweighting grows with the SQUARE of
depth, so 4x the limit is 16x the cost. A flagged target writes a `TOO_DEEP`
marker in its run directory and exits 3, which is a decision for a human --
lower `--diff`, or accept the cost with a higher `--max-depth` -- rather
than something to discover from a task still running next week.

Not hhfilter, which EVcouplings' own `seqid_filter` would use: the
`fold-bioinf` build dies with SIGILL on these nodes, on compute nodes and
the login node alike. mmseqs implements the same diversity filter and ships
with the `evedesign-spurs` environment.

## Known coverage limits

Worth knowing before spending GPU hours, since they cap achievable recall
whatever the method does:

- **Structure.** 99.7% of allosteric and 96.1% of active-site residues fall
  inside the chosen structures' SIFTS spans. Nine targets have no
  active-site residue resolved, so they cannot be routed from, though they
  are still fine for the deconvolution. Note this counts SIFTS *spans*: a
  span can still contain unresolved loops, so it is an upper bound.
- **Alignment.** The couplings graph only spans columns surviving
  `minimum_column_coverage` (70 by default), which is typically narrower
  than the full sequence. How many allosteric residues fall outside it has
  not been measured yet.

## A note on the array index

`spurs_scan_one.py` and `couplings_one.py` both default `--index` to
`$LSB_JOBINDEX` read from the environment, and the submit script does not
pass it. That is deliberate: `bsub` takes its command as direct argv with no
shell, so a literal `$LSB_JOBINDEX` on the command line arrives unexpanded
and argparse rejects it -- failing every task in the array for the same
reason, instantly, which is easy to mistake for a real problem with the
work. Pass `--index N` explicitly only when running a single target by hand.
