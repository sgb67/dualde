"""Tests for the generative pipeline stages.

Everything here runs without network, without torch and without EVcouplings:
the pieces that talk to those are thin, while the pieces that reshape data
are where a silent error would corrupt a coupling model or misplace a
residue. Those are what is tested.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import importlib.util
import warnings

import pytest

from dualde.align import count_a3m_sequences, read_fasta_records
from dualde.couplings import a3m_to_focus_alignment, iter_a3m
from dualde.pipeline import STAGES, PipelineConfig, stage_costs
from dualde.stability import SPURS_ALPHABET, scan_to_long

# Valid a3m: every record has the same six match columns (uppercase or '-'),
# and may carry extra lowercase insertion columns on top. UniRef100_B has one
# insertion after V, so it is 7 characters that must convert back to 6.
A3M = """>101
MKVLAA
>UniRef100_A
MKVLAA
>UniRef100_B
MKVvLAA
>UniRef100_C
M-VLAA
"""


@pytest.fixture
def a3m_file(tmp_path: Path) -> Path:
    path = tmp_path / "q.a3m"
    path.write_text(A3M)
    return path


def test_iter_a3m_streams_all_records(a3m_file: Path):
    records = list(iter_a3m(a3m_file))
    assert [h for h, _ in records] == [
        "101",
        "UniRef100_A",
        "UniRef100_B",
        "UniRef100_C",
    ]


def test_count_a3m_sequences(a3m_file: Path):
    assert count_a3m_sequences(a3m_file) == 4


def test_a3m_conversion_drops_insertions_and_restores_query(a3m_file: Path, tmp_path: Path):
    out = tmp_path / "focus.fasta"
    stats = a3m_to_focus_alignment(a3m_file, out, query_id="P12345", logger=lambda _: None)

    assert stats.query_id == "P12345"
    assert stats.query_length == 6
    assert stats.n_in == 4

    records = read_fasta_records(out)
    # the server's >101 placeholder must not survive: EVcouplings finds its
    # focus sequence by matching sequence_id against the header
    assert records[0][0] == "P12345/1-6"
    assert records[0][1] == "MKVLAA"
    # every row is the query length, which is what a Potts model is defined over
    assert {len(seq) for _, seq in records} == {6}
    # the insertion column in UniRef100_B is dropped, leaving the match columns
    assert dict(records)["UniRef100_B"] == "MKVLAA"
    # a match-column gap is kept: it is real alignment information
    assert dict(records)["UniRef100_C"] == "M-VLAA"


def test_a3m_conversion_honours_first_index(a3m_file: Path, tmp_path: Path):
    out = tmp_path / "focus.fasta"
    a3m_to_focus_alignment(
        a3m_file, out, query_id="P12345", first_index=25, logger=lambda _: None
    )
    header = read_fasta_records(out)[0][0]
    assert header == "P12345/25-30"


def test_a3m_conversion_drops_wrong_length_rows(tmp_path: Path):
    src = tmp_path / "ragged.a3m"
    src.write_text(">101\nMKVL\n>good\nMKVL\n>short\nMK\n")
    out = tmp_path / "focus.fasta"
    stats = a3m_to_focus_alignment(src, out, query_id="Q1", logger=lambda _: None)
    assert stats.n_written == 2
    assert stats.n_dropped_length == 1


def test_a3m_conversion_rejects_empty_file(tmp_path: Path):
    src = tmp_path / "empty.a3m"
    src.write_text("")
    with pytest.raises(ValueError, match="empty"):
        a3m_to_focus_alignment(src, tmp_path / "o.fasta", query_id="Q1", logger=lambda _: None)


def test_scan_to_long_matches_shipped_schema():
    idx = pd.MultiIndex.from_tuples(
        [(0, 9, "G"), (0, 10, "A")], names=["entity", "pos", "ref"]
    )
    wide = pd.DataFrame(
        [[float(i) for i in range(20)], [float(i) for i in range(20)]],
        index=idx,
        columns=list(SPURS_ALPHABET),
    )
    long = scan_to_long(wide)

    assert list(long.columns) == [
        "mutant", "spurs", "wt", "subs", "uniprot_position",
    ]
    # 2 positions x 19 non-synonymous substitutions
    assert len(long) == 38
    assert "G9A" in set(long["mutant"])
    # the synonymous diagonal is a structural zero, not a prediction
    assert "G9G" not in set(long["mutant"])
    assert not (long["wt"] == long["subs"]).any()


def test_scan_to_long_rejects_unexpected_index():
    wide = pd.DataFrame([[1.0]], columns=["A"])
    with pytest.raises(ValueError, match="MultiIndex"):
        scan_to_long(wide)


def test_pipeline_config_from_shipped_example(tmp_path: Path):
    cfg_path = Path(__file__).resolve().parents[1] / "examples" / "NUDT15_HUMAN" / "config.json"
    if not cfg_path.is_file():
        pytest.skip("NUDT15 example not present")
    cfg = PipelineConfig.from_json(cfg_path, sequence="MKV" * 10, run_dir=tmp_path)

    assert cfg.protein == "NUDT15_HUMAN"
    assert cfg.pdb_id == "5lpg"
    assert cfg.uniprot_ac == "Q9NV35"
    # keys the dataclass does not model must survive for the notebooks
    original = json.loads(cfg_path.read_text())
    assert cfg.extra["couplings_file"] == original["couplings_file"]


def test_pipeline_rejects_unknown_stage(tmp_path: Path):
    from dualde.pipeline import run_pipeline

    cfg = PipelineConfig(protein="X", sequence="MKV", run_dir=tmp_path)
    with pytest.raises(ValueError, match="unknown stage"):
        run_pipeline(cfg, stages=["align", "nonsense"])


def test_stage_costs_cover_every_stage():
    assert set(stage_costs()) == set(STAGES)


# --- sign convention -------------------------------------------------
# The shipped spurs tables are raw ddG (destabilizing positive). Emitting
# the opposite sign raises nothing and silently inverts the stability axis
# of the deconvolution, so it is checked rather than trusted.

def _fake_scan(destabilizing_positive: bool) -> pd.DataFrame:
    rows = []
    for pos, wt in enumerate("MKVLAA", start=1):
        for subs in SPURS_ALPHABET:
            if subs == wt:
                continue
            # P/G destabilizing, everything else mildly neutral
            ddg = 2.0 if subs in "PG" else 0.1
            rows.append(
                {
                    "mutant": f"{wt}{pos}{subs}",
                    "spurs": ddg if destabilizing_positive else -ddg,
                    "wt": wt,
                    "subs": subs,
                    "uniprot_position": pos,
                }
            )
    return pd.DataFrame(rows)


def test_sign_convention_detects_raw_ddg():
    from dualde.stability import sign_convention

    convention, margin = sign_convention(_fake_scan(True))
    assert convention == "destabilizing_positive"
    assert margin > 0


def test_sign_convention_detects_negated():
    from dualde.stability import sign_convention

    convention, margin = sign_convention(_fake_scan(False))
    assert convention == "stabilizing_positive"
    assert margin < 0


def test_sign_convention_on_shipped_table():
    from dualde.stability import sign_convention

    path = (
        Path(__file__).resolve().parents[1]
        / "examples" / "NUDT15_HUMAN" / "scores" / "5lpg_spurs.csv"
    )
    if not path.is_file():
        pytest.skip("NUDT15 example not present")
    convention, _ = sign_convention(pd.read_csv(path))
    # neg_spurs = -spurs is what the deconvolution consumes, so this must
    # stay raw ddG or the stability axis inverts
    assert convention == "destabilizing_positive"


def test_sign_convention_rejects_wrong_columns():
    from dualde.stability import sign_convention

    with pytest.raises(ValueError, match="subs"):
        sign_convention(pd.DataFrame({"spurs": [1.0]}))


# --------------------------------------------------------------------
# mutate stage -> evolutionary axis
# --------------------------------------------------------------------

def _mutation_matrix_csv(tmp_path):
    """A miniature of what EVcouplings' mutate stage writes."""
    rows = []
    for pos, wt in ((10, "A"), (11, "C"), (12, "D")):
        for subs in ("G", "P", "V"):
            rows.append(
                {
                    "segment": "A_1",
                    "mutant": f"{wt}{pos}{subs}",
                    "pos": pos,
                    "wt": wt,
                    "subs": subs,
                    "frequency": 0.1,
                    "column_conservation": 0.5,
                    "prediction_epistatic": -1.0 * len(rows),
                    "prediction_independent": -0.5 * len(rows),
                }
            )
    path = tmp_path / "x_single_mutant_matrix.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_read_mutation_matrix_exposes_evo_and_evmutation(tmp_path):
    from dualde.couplings import read_mutation_matrix

    df = read_mutation_matrix(_mutation_matrix_csv(tmp_path))
    assert len(df) == 9
    # EVmutation is the alias the examples' score_col convention is built on
    assert (df["evo"] == df["EVmutation"]).all()
    assert (df["evo"] == df["prediction_epistatic"]).all()
    assert df["target_pos"].tolist() == [10] * 3 + [11] * 3 + [12] * 3


def test_read_mutation_matrix_can_select_independent_model(tmp_path):
    from dualde.couplings import read_mutation_matrix

    df = read_mutation_matrix(
        _mutation_matrix_csv(tmp_path), evo_col="prediction_independent"
    )
    assert (df["evo"] == df["prediction_independent"]).all()


def test_read_mutation_matrix_rejects_wrong_table(tmp_path):
    from dualde.couplings import read_mutation_matrix

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="not a mutation matrix"):
        read_mutation_matrix(bad)


def test_read_mutation_matrix_rejects_unknown_evo_col(tmp_path):
    from dualde.couplings import read_mutation_matrix

    with pytest.raises(ValueError, match="evo_col"):
        read_mutation_matrix(_mutation_matrix_csv(tmp_path), evo_col="nope")


# --------------------------------------------------------------------
# DMS-free merge
# --------------------------------------------------------------------

def test_merge_evo_spurs_flips_stability_sign(tmp_path):
    from dualde.couplings import read_mutation_matrix
    from dualde.deconvolution import merge_evo_spurs

    evo = read_mutation_matrix(_mutation_matrix_csv(tmp_path))
    spurs = pd.DataFrame(
        {
            "mutant": ["A10G", "A10P", "C11V"],
            "spurs": [1.5, -2.0, 0.25],
            "wt": ["A", "A", "C"],
            "subs": ["G", "P", "V"],
            "uniprot_position": [10, 10, 11],
        }
    )
    merged = merge_evo_spurs(evo, spurs)

    assert len(merged) == 3
    # stabilizing > 0 on the SPURS side becomes the DMS abundance sign
    assert merged.set_index("mutant").loc["A10G", "neg_spurs"] == -1.5
    assert (merged["stability"] == merged["neg_spurs"]).all()
    # the evolutionary score stands in for activity
    assert (merged["activity"] == merged["EVmutation"]).all()
    assert "target_pos" in merged.columns


def test_merge_evo_spurs_rejects_disjoint_tables(tmp_path):
    from dualde.couplings import read_mutation_matrix
    from dualde.deconvolution import merge_evo_spurs

    evo = read_mutation_matrix(_mutation_matrix_csv(tmp_path))
    spurs = pd.DataFrame({"mutant": ["Z99Q"], "spurs": [0.1]})
    with pytest.raises(ValueError, match="no mutants in common"):
        merge_evo_spurs(evo, spurs)


def test_merge_evo_spurs_requires_columns(tmp_path):
    from dualde.deconvolution import merge_evo_spurs

    with pytest.raises(ValueError, match="missing columns"):
        merge_evo_spurs(pd.DataFrame({"mutant": ["A1G"]}), pd.DataFrame({"mutant": ["A1G"], "spurs": [0.0]}))


# --------------------------------------------------------------------
# active-site residues given directly
# --------------------------------------------------------------------

def _scores_for_endpoints():
    return pd.DataFrame(
        {
            "mutant": [f"A{p}G" for p in range(1, 11)],
            "target_pos": list(range(1, 11)),
            "score": [float(p) for p in range(1, 11)],
        }
    )


def test_select_endpoints_accepts_explicit_sources():
    from dualde.routing import select_path_endpoints

    sources, targets, checks = select_path_endpoints(
        df_scores=_scores_for_endpoints(),
        functional_residues_df=None,
        active_site_ligands=None,
        score_col="score",
        low_score_percentile=20.0,
        source_positions=[7, 3, 3],
    )
    assert sources == [3, 7]          # sorted and deduplicated
    assert targets == [1, 2]          # bottom 20% of 10 rows
    assert checks["sources_given_directly"] is True


def test_select_endpoints_needs_sources_from_somewhere():
    from dualde.routing import select_path_endpoints

    with pytest.raises(ValueError, match="source_positions"):
        select_path_endpoints(
            df_scores=_scores_for_endpoints(),
            functional_residues_df=None,
            active_site_ligands=["ATP"],
            score_col="score",
        )


def test_select_endpoints_rejects_empty_sources():
    from dualde.routing import select_path_endpoints

    with pytest.raises(ValueError, match="empty"):
        select_path_endpoints(
            df_scores=_scores_for_endpoints(),
            functional_residues_df=None,
            active_site_ligands=None,
            score_col="score",
            source_positions=[],
        )


def test_ligand_route_still_works():
    """The explicit-sources path must not disturb the ligand derivation."""
    from dualde.routing import select_path_endpoints

    func = pd.DataFrame(
        {
            "target_pos": [4, 5, 9],
            "residue_name": ["ATP", "ATP", "HOH"],
            "contact_type": ["ligand", "ligand", "ligand"],
        }
    )
    sources, _, checks = select_path_endpoints(
        df_scores=_scores_for_endpoints(),
        functional_residues_df=func,
        active_site_ligands=["ATP"],
        score_col="score",
    )
    assert sources == [4, 5]
    assert checks["sources_given_directly"] is False
    assert checks["ligands_present_in_file"] == ["ATP", "HOH"]


# --------------------------------------------------------------------
# CLI argument parsing
# --------------------------------------------------------------------

def test_parse_positions_handles_ranges_and_duplicates():
    from dualde.__main__ import _parse_positions

    assert _parse_positions("12,40-42,77,12") == [12, 40, 41, 42, 77]
    assert _parse_positions("5") == [5]
    assert _parse_positions(" 7 , 9 ") == [7, 9]
    assert _parse_positions(None) is None


def test_parse_positions_rejects_bad_input():
    from dualde.__main__ import _parse_positions

    with pytest.raises(ValueError, match="descending"):
        _parse_positions("40-30")
    with pytest.raises(ValueError):
        _parse_positions("abc")


def test_read_sequence_from_fasta(tmp_path):
    from dualde.__main__ import _read_sequence

    f = tmp_path / "q.fasta"
    f.write_text(">NUDT15 some description\nMTAS\nQVPL\n>other\nWWWW\n")
    assert _read_sequence(f) == "MTASQVPL"


def test_read_sequence_from_bare_file(tmp_path):
    from dualde.__main__ import _read_sequence

    f = tmp_path / "q.txt"
    f.write_text("mtas qvpl\n")
    assert _read_sequence(f) == "MTASQVPL"


def test_read_sequence_rejects_empty(tmp_path):
    from dualde.__main__ import _read_sequence

    f = tmp_path / "e.fasta"
    f.write_text("")
    with pytest.raises(ValueError, match="empty"):
        _read_sequence(f)


def test_cli_stages_subcommand_runs(capsys):
    from dualde.__main__ import main

    assert main(["stages"]) == 0
    out = capsys.readouterr().out
    assert "couplings" in out and "HEAVY" in out


# --------------------------------------------------------------------
# sources that the coupling graph does not contain
# --------------------------------------------------------------------

def _tiny_couplings_csv(tmp_path):
    """A 4-residue graph spanning positions 10-13."""
    rows = []
    for i, j in ((10, 11), (11, 12), (12, 13), (10, 13)):
        rows.append({"i": i, "j": j, "probability": 0.95, "dist": 4.0, "cn": 1.0})
    path = tmp_path / "c.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _tiny_scores():
    return pd.DataFrame(
        {
            "mutant": [f"A{p}G" for p in (10, 11, 12, 13)],
            "target_pos": [10, 11, 12, 13],
            "activity": [0.1, 0.2, 0.3, 0.4],
            "stability": [0.9, 0.9, 0.9, 0.9],
            "minimum_distance": [1.0, 9.0, 9.0, 9.0],
            "score": [0.4, 0.3, 0.2, 0.1],
        }
    )


def test_route_warns_about_sources_outside_the_graph(tmp_path):
    from dualde.routing import run_information_transfer_pipeline

    with pytest.warns(UserWarning, match="absent from the coupling graph"):
        out = run_information_transfer_pipeline(
            all_merged_df=_tiny_scores(),
            couplings_file=str(_tiny_couplings_csv(tmp_path)),
            functional_residues_file=None,
            active_site_ligands=None,
            activity_wt=0.5,
            abundance_wt=0.5,
            score_col="score",
            low_score_percentile=50.0,
            prob_threshold=0.7,
            n_paths=2,
            seq_len=13,
            verbose=False,
            source_positions=[10, 999],
        )
    assert len(out["paths_df"]) > 0


def test_route_raises_when_no_source_is_in_the_graph(tmp_path):
    from dualde.routing import run_information_transfer_pipeline

    with pytest.raises(ValueError, match="numbering probably does not match"):
        run_information_transfer_pipeline(
            all_merged_df=_tiny_scores(),
            couplings_file=str(_tiny_couplings_csv(tmp_path)),
            functional_residues_file=None,
            active_site_ligands=None,
            activity_wt=0.5,
            abundance_wt=0.5,
            score_col="score",
            low_score_percentile=50.0,
            prob_threshold=0.7,
            n_paths=2,
            seq_len=13,
            verbose=False,
            source_positions=[900, 999],
        )


# --------------------------------------------------------------------
# optional compare stage / depth reduction
# --------------------------------------------------------------------

#: build_config templates from EVcouplings' own shipped sample config, so
#: these cannot run in an environment that lacks it (the SPURS env does).
needs_evcouplings = pytest.mark.skipif(
    importlib.util.find_spec("evcouplings") is None,
    reason="evcouplings not installed in this environment",
)


def _config_kwargs(tmp_path):
    aln = tmp_path / "aln.fasta"; aln.write_text(">q/1-4\nMKVL\n")
    seq = tmp_path / "q.fasta";   seq.write_text(">q\nMKVL\n")
    return dict(prefix=str(tmp_path / "q"), sequence_id="q",
                alignment_file=aln, sequence_file=seq, plmc_binary="plmc")


@needs_evcouplings
def test_compare_can_be_skipped_without_sifts(tmp_path):
    from dualde.couplings import build_config

    cfg = build_config(run_compare=False, **_config_kwargs(tmp_path))
    assert cfg["stages"] == ["align", "couplings", "mutate"]
    # the sample config's placeholder SIFTS paths must not survive
    assert cfg["databases"]["sifts_mapping_table"] is None
    assert cfg["databases"]["sifts_sequence_db"] is None


@needs_evcouplings
def test_compare_requires_sifts_when_enabled(tmp_path):
    from dualde.couplings import build_config

    with pytest.raises(ValueError, match="run_compare=False"):
        build_config(run_compare=True, **_config_kwargs(tmp_path))


@needs_evcouplings
def test_compare_enabled_keeps_stage_and_sifts(tmp_path):
    from dualde.couplings import build_config

    cfg = build_config(sifts_mapping_table="s.csv", sifts_sequence_db="s.fa",
                       **_config_kwargs(tmp_path))
    assert cfg["stages"] == ["align", "couplings", "compare", "mutate"]
    assert cfg["databases"]["sifts_mapping_table"] == "s.csv"


@needs_evcouplings
def test_mutate_can_be_skipped(tmp_path):
    from dualde.couplings import build_config

    cfg = build_config(run_compare=False, run_mutate=False, **_config_kwargs(tmp_path))
    assert cfg["stages"] == ["align", "couplings"]


def test_filter_a3m_diversity_reports_missing_input(tmp_path):
    from dualde.couplings import filter_a3m_diversity

    with pytest.raises(FileNotFoundError):
        filter_a3m_diversity(tmp_path / "nope.a3m", tmp_path / "out.a3m")


def test_filter_a3m_diversity_raises_on_bad_binary(tmp_path):
    from dualde.couplings import filter_a3m_diversity

    a3m = tmp_path / "in.a3m"; a3m.write_text(">q\nMKVL\n>s1\nMKVI\n")
    with pytest.raises(RuntimeError, match="mmseqs filtera3m failed"):
        filter_a3m_diversity(a3m, tmp_path / "out.a3m",
                             mmseqs_binary="definitely-not-a-real-binary")


def test_filter_warns_when_still_too_deep(tmp_path, monkeypatch):
    """A filtered alignment above warn_above must be flagged, not run quietly."""
    import dualde.couplings as C

    out = tmp_path / "out.a3m"

    class _Proc:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kw):
        # mmseqs would write the output; stand in for it
        Path(cmd[3]).write_text("".join(f">s{i}\nMKVL\n" for i in range(5)))
        return _Proc()

    import subprocess

    monkeypatch.setattr(subprocess, "run", fake_run)

    a3m = tmp_path / "in.a3m"
    a3m.write_text("".join(f">s{i}\nMKVL\n" for i in range(9)))

    with pytest.warns(UserWarning, match="still has 5 sequences after filtering"):
        before, after = C.filter_a3m_diversity(
            a3m, out, diff=2, warn_above=4, logger=lambda m: None
        )
    assert (before, after) == (9, 5)


def test_filter_silent_when_within_limit(tmp_path, monkeypatch):
    import subprocess

    import dualde.couplings as C

    class _Proc:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kw):
        Path(cmd[3]).write_text("".join(f">s{i}\nMKVL\n" for i in range(3)))
        return _Proc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    a3m = tmp_path / "in.a3m"; a3m.write_text(">q\nMKVL\n")

    with warnings.catch_warnings():
        warnings.simplefilter("error")      # any warning fails the test
        C.filter_a3m_diversity(a3m, tmp_path / "o.a3m", warn_above=100,
                               logger=lambda m: None)
