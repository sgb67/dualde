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
