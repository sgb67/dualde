"""Command line entry point: ``python -m dualde``.

Two subcommands::

    python -m dualde stages              # what each stage costs and where to run it
    python -m dualde run --config ...    # run some or all of the pipeline

``run`` is deliberately stage-selectable rather than all-or-nothing. Two of
the five stages are heavy enough to need a compute node (see ``stages``), so
the normal way to drive a real protein is several invocations -- the light
ones wherever you are, the heavy ones submitted -- against the same
``--run-dir``. Stages skip themselves when their output already exists, so
re-running a prefix of the pipeline is free.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dualde.pipeline import STAGES, PipelineConfig, run_pipeline, stage_costs


def _read_sequence(path: Path) -> str:
    """First record of a FASTA, or a bare sequence file."""
    text = path.read_text().strip()
    if not text:
        raise ValueError(f"{path} is empty")
    if text.startswith(">"):
        records = text.split(">")
        first = records[1].splitlines()
        seq = "".join(line.strip() for line in first[1:])
    else:
        seq = "".join(text.split())
    if not seq:
        raise ValueError(f"no sequence in {path}")
    return seq.upper()


def _parse_positions(raw: str | None) -> list[int] | None:
    """``"12,40-42,77"`` -> ``[12, 40, 41, 42, 77]``."""
    if raw is None:
        return None
    out: list[int] = []
    for part in raw.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part[1:]:
            lo, hi = part.split("-", 1)
            if int(hi) < int(lo):
                raise ValueError(f"descending range '{part}'")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError("no positions parsed")
    return sorted(set(out))


def _cmd_stages(_args: argparse.Namespace) -> int:
    width = max(len(s) for s in STAGES)
    for stage, cost in stage_costs().items():
        print(f"  {stage:<{width}}  {cost}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    sequence = _read_sequence(Path(args.sequence))
    config = PipelineConfig.from_json(args.config, sequence, args.run_dir)

    if args.source_positions is not None:
        config.source_positions = _parse_positions(args.source_positions)
    for name in ("sifts_mapping_table", "sifts_sequence_db"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, Path(value))
    if args.plmc is not None:
        config.plmc_binary = args.plmc

    stages = args.stages or list(STAGES)
    state = run_pipeline(
        config, stages=stages, overwrite=args.overwrite, logger=print
    )
    if args.json:
        print(json.dumps(state, indent=2, default=str))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dualde", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stages", help="print each stage's cost").set_defaults(
        func=_cmd_stages
    )

    run = sub.add_parser("run", help="run pipeline stages")
    run.add_argument("--config", required=True, help="config.json for the protein")
    run.add_argument("--sequence", required=True, help="FASTA (or bare sequence) file")
    run.add_argument("--run-dir", required=True, help="where outputs go")
    run.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        help=f"subset of {list(STAGES)}; default all, in order",
    )
    run.add_argument(
        "--source-positions",
        help="active-site residues as '12,40-42,77'; overrides ligand lookup",
    )
    run.add_argument("--sifts-mapping-table", help="SIFTS pdb_chain_uniprot table")
    run.add_argument("--sifts-sequence-db", help="SIFTS sequence database")
    run.add_argument("--plmc", help="path to the plmc binary")
    run.add_argument(
        "--overwrite", action="store_true", help="rebuild stages that already have output"
    )
    run.add_argument("--json", action="store_true", help="print the state dict at the end")
    run.set_defaults(func=_cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
