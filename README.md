# dualde

**Dual-graph deconvolution of enzyme fitness**

**dualde** separates evolutionary constraint from stability for
single-residue substitutions, and then traces putative catalytic effects along
an [EVcouplings](https://evcouplings.org) residue–residue graph.

This repository is the accompanying software and a complete **NUDT15 /
PDB 5lpg** example. Paths are relative to the clone. Reproducing the example
does not require a GPU or model weights.

---

## Overview

| Notebook | Role |
|----------|------|
| `00_pipeline.ipynb` | **Start here.** The whole pipeline end to end, sequence to paths, with each step explained |
| `01_structures.ipynb` | Mapping, identity filter, contacts, RMSD |
| `02_deconvolution.ipynb` | ESM-2, EVmutation, SPURS, DMS, rank-difference KDE |
| `03_routing.ipynb` | b0.5 coupling paths and contact / RSA null tests |

Scores and the coupling graph are the tables shipped under `examples/`. Notebooks run on CPU. RSA uses [FreeSASA](https://freesasa.github.io/).

Protein-specific settings live in `examples/<protein>/config.json` (PDB id,
chain, ligand residue names, DMS cutoffs). The Python API does not hard-code
NUDT15.

---

## Requirements

- A conda environment with **Python 3.10** (already created)
- NUDT15 example: tens of MB of disk
- FreeSASA, for the RSA nulls in `03_routing.ipynb`

Core dependencies: `pandas`, `numpy`, `scipy`, `biopython`, `freesasa`,
`networkx`, `matplotlib`, `seaborn`.

---

## Installation

Activate your existing Python 3.10 conda env, then install dualde into it.

Source `scripts/env.sh` **before pip** so wheels and model caches go to
`$DUALDE_CACHE` (default `<clone>/.cache`), not `$HOME`.

```bash
cd dualde
source scripts/env.sh

python -m pip install -U pip
python -m pip install -e ".[notebooks]"
python -m ipykernel install --sys-prefix --name dualde --display-name dualde

python -c "from dualde import load_example, cache_root; print(load_example()[0]); print(cache_root())"
```

`".[notebooks]"` installs Jupyter (`jupyter`, `ipykernel`, `nbclient`,
`nbconvert`, `nbformat`).

If HTTPS clone requires credentials, use SSH (`git@github.com:sgb67/dualde.git`)
or an archival zip.

---

## Reproducing the NUDT15 example

```bash
cd dualde
# conda activate /path/to/your/<env>
source scripts/env.sh
jupyter lab notebooks/
```

Run `01_structures.ipynb`, `02_deconvolution.ipynb`, then `03_routing.ipynb`.
Outputs go to `examples/NUDT15_HUMAN/outputs/`.

Cached SPURS values are raw ΔΔ*G* (wild type = 0). Deconvolution uses −SPURS.

---

## EVcouplings webserver

dualde does not fit a Potts model. For a new protein:

1. Submit the FASTA at [evcouplings.org](https://evcouplings.org).
2. Download the single-mutant / EVmutation table (labels such as `Q144A`).
3. Download `*CouplingScoresCompared_all.csv` (`i`, `j`, `probability`, `dist`).
   `dist` is the minimum heavy-atom distance (Å), the smaller of `dist_intra`
   and `dist_multimer`. `dist_cutoff` (5 Å in the example) zeroes the coupling
   probability of pairs farther than that. It is not the Cα contact graph.
   The NUDT15 example routes on the bitscore 0.5 graph
   (`couplings/b0.5_CouplingScoresCompared_all.csv`). Evolutionary scores in
   `scores/phenotype.csv` and `scores/evolutionary.csv`, including EVE, are the
   b0.5 scores.

---

## From sequence alone

The route above starts from tables you supply. The `dualde.pipeline` module
runs the whole thing from a sequence instead, in five stages:

| Stage | In | Out | Cost |
|-------|----|-----|------|
| `align` | query sequence | `msa/<name>.a3m` | light CPU, hours waiting on the ColabFold MMseqs2 API |
| `couplings` | the a3m | coupling graph, remapped homologous structures, single mutant matrix | **heavy** — plmc scales with (sequences) × (length)² |
| `stability` | structure + sequence | `scores/<pdb>_spurs.csv` | heavy — a torch model |
| `deconvolve` | the two score tables | `deconvolution/merged.csv` | light |
| `route` | graph + scores | `routing/paths.csv` | light |

```bash
python -m dualde stages          # the table above, at the terminal
python -m dualde run \
    --config examples/NUDT15_HUMAN/config.json \
    --sequence examples/NUDT15_HUMAN/NUDT15_HUMAN.fasta \
    --run-dir runs/NUDT15 \
    --source-positions 15,16,34,37-38,44-49,67,83,88,90,92,94,116
```

Stages skip themselves when their output already exists, and `--stages` takes
a subset, so the normal way to drive a real protein is several invocations
against one `--run-dir` — the light stages wherever you are, `couplings` and
`stability` submitted to a compute node.

`couplings` needs SIFTS (`--sifts-mapping-table`, `--sifts-sequence-db`) and
a `plmc` binary; it is the `compare` stage that uses SIFTS, to remap
homologous structures onto the query numbering.

### Working without a DMS

`EVmutation_neg_spurs_model` is built from predictions rather than
measurements. That substitution works only because both axes put wild type at
zero — EVcouplings mutation effects are log-odds against the wild-type
sequence, and a SPURS ΔΔ*G* is a difference from the wild-type structure — so
`activity_wt` and `abundance_wt` default to `0.0` here, not the `0.45` the
DMS-backed example uses. Read the `activity` column as predicted *fitness*,
not catalytic activity: it still has the stability signal folded into it,
which is exactly what the deconvolution separates.

On NUDT15 the generated evolutionary scores match the shipped ones at
Spearman ρ = 0.91, and predict the experimental DMS about equally well
(activity ρ = 0.595 generated vs 0.605 shipped; stability 0.437 vs 0.450).

### Giving the active site directly

`--source-positions` names the active-site residues, in the **coupling
graph's numbering**, and skips the ligand lookup entirely. Use it when the
site is known from the literature, or when no homologous structure resolves
the ligand.

The graph covers only the alignment columns that survive
`minimum_column_coverage` (default 70), so it is usually narrower than the
full sequence — on the regenerated NUDT15 run it spans 13–129, and positions
135–138 of that protein's active site simply are not in it. dualde warns and
names the positions it had to drop, and refuses outright if none of them are
in the graph, which is what a PDB-versus-UniProt numbering mistake looks
like. Lowering `minimum_column_coverage` widens the graph at the cost of
including poorly aligned columns.

Deriving sources from ligand contacts instead still needs a contacts table
(`contacts/contacts.csv` under the run directory); building one is the
`dualde.contacts` + `dualde.mapping` route described in the next section, and
the pipeline does not do it for you. Without that table `minimum_distance` is
NaN and `functional_site` is `False` everywhere, which is why sources should
come from `--source-positions` on a structure-free run.

---

## Applying dualde to a new protein

Copy `examples/NUDT15_HUMAN/` (or start an empty `examples/<id>/` tree) and
edit `config.json`. Then:

1. **Mapping.** A JSON record with one or more `position_mapping` fragments.
   Each fragment lists UniProt and **PDB ATOM** residue ranges (and optionally
   SEQRES). SIFTS: download
   [pdb_chain_uniprot.csv.gz](https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/csv/pdb_chain_uniprot.csv.gz)
   and call `mapping_entries_from_sifts`. Discontinuous chains are multiple
   fragments, not a single offset.
2. **Structures and contacts.** `select_structures` fetches every mapped PDB.
   Keep chains whose identity to the query is ≥ `min_identity` (default 0.6,
   over the full query length). `residue_contacts_from_structures` then scores
   ligands and homodimer interfaces on those hits
   (`interface_distance_cutoff`, all-atom). Protein partners must also
   belong to the PDBe preferred biological assembly (with the query chain);
   crystal-packing copies are ignored. RMSD clustering is only used to justify
   the representative PDB for SPURS; it does not drop contact sites.
3. **Evolution.** A table with `mutation` / `ESM2_650M`, plus `EVmutation` from EVcouplings.
4. **Stability.** A UniProt-numbered raw ΔΔ*G* table (`spurs`). Deconvolution uses −SPURS.
5. **Deconvolution, routing, and null tests.** `02_deconvolution.ipynb` writes
   the rank-difference scores, including `score_col`
   (`EVmutation_neg_spurs_model`). Routing reads `scores/phenotype.csv`
   (mutants with activity, stability, and
   `routing_score_col` = `EVmutation_neg_spurs_multi_min_model`) and the b0.5
   coupling graph. Reference paths for the example proteins are in
   `examples/routing_results/`. Paths with more than `min_n_edges` edges are
   passed to the three null tests. `contact_distance_cutoff` is the Cα–Cα distance
   used only to build the contact graph for the structural null tests.
   `interface_distance_cutoff` is the separate all-atom cutoff for recording
   ligand and homodimer contacts. `functional_dist_cutoff` then marks
   functional residues on that contact table.

---

## Citation

Please cite the dualde preprint and the methods it wraps:

- **dualde.** Garcia Busto, S. *et al.* *bioRxiv* (2026). doi:10.64898/2026.10.15.759402
- **ESM-2.** Lin, Z. *et al.* *Science* **379**, 1123–1130 (2023).
- **SPURS.** Li, P. & Luo, Y. *Nat. Commun.* (2025). doi:10.1038/s41467-025-67609-4
- **EVcouplings.** Hopf, T. A. *et al.* *Nat. Biotechnol.* **35**, 128–135 (2017). Software: Hopf, T. A. *et al.* *Bioinformatics* **35**, 1582–1584 (2019).
- **NUDT15 DMS.** Yan, R. *et al.* (2020), tables under `examples/NUDT15_HUMAN/dms/`.

See `CITATION.cff`.

## License

MIT (`LICENSE`).
