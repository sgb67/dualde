#!/bin/bash
# Submit the SPURS stability scans as an LSF array on the cub22 GPU cluster.
#
#   ./submit_spurs_cub22.sh [--dry-run] [--max-concurrent N] [--overwrite]
#
# SUBMIT THIS FROM A cub22 HEAD NODE. The queue is called "training-normal"
# there; from a farm22 head node the same queue is only visible as
# "cub22-training-normal", and a bare -q training-normal will not resolve.
# The script refuses to submit from the wrong cluster rather than letting you
# find out from a pending job that never starts.
#
# Run prepare_spurs_inputs.py FIRST, on farm22 -- it downloads the structures,
# and the GPU nodes may have no internet.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BENCH="${BENCH:-/lustre/scratch125/gengen/projects_v2/sgb_enzyme_design/evedesign_prelim/dualde_backup/benchmark}"
SIFTS="${SIFTS:-/lustre/scratch125/gengen/projects_v2/sgb_enzyme_design/sifts_2025-08-06.csv}"
PYTHON="${PYTHON:-/software/conda/users/sb79/evedesign-spurs/bin/python}"
MANIFEST="${MANIFEST:-$HERE/manifest.csv}"
OUT_DIR="${OUT_DIR:-$HERE/spurs}"
LOG_DIR="${LOG_DIR:-$HERE/logs/spurs}"
CACHE_DIR="${CACHE_DIR:-$HERE/spurs_cache}"

# The AI-acceleration queues REQUIRE a project cost code; the ordinary CPU
# queues reject one. s10923 is the code the other GPU work on this project
# uses (see pg2_db/AL_benchmark/config.sh).
QUEUE="${QUEUE:-training-normal}"
GROUP="${GROUP:-s10923}"
CORES="${CORES:-2}"
MEM_MB="${MEM_MB:-32000}"
# SPURS holds one structure plus an ESM-style trunk. 12 GB lets several tasks
# share an L40S (47.8 GB); raise it if a task OOMs on a long chain.
GMEM="${GMEM:-12000}"
MAX_CONCURRENT="${MAX_CONCURRENT:-8}"

DRY=0; OVERWRITE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)        DRY=1 ;;
        --overwrite)      OVERWRITE="--overwrite" ;;
        --max-concurrent) MAX_CONCURRENT="$2"; shift ;;
        -h|--help)        sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

# ---------------------------------------------------------------- pre-flight
CLUSTER="$(lsid 2>/dev/null | sed -n 's/.*cluster name is *//p' | tr -d ' ')"
if [[ "$CLUSTER" != "cub22" ]]; then
    echo "refusing to submit: this is cluster '${CLUSTER:-unknown}', not cub22." >&2
    echo "The '$QUEUE' queue only resolves from a cub22 head node." >&2
    exit 1
fi

for f in "$MANIFEST" "$SIFTS" "$BENCH/seqs/targets.fasta" "$PYTHON" \
         "$HERE/spurs_scan_one.py"; do
    [[ -e "$f" ]] || { echo "missing: $f" >&2; exit 1; }
done

N=$(( $(wc -l < "$MANIFEST") - 1 ))
(( N > 0 )) || { echo "manifest is empty: $MANIFEST" >&2; exit 1; }

mkdir -p "$OUT_DIR" "$LOG_DIR" "$CACHE_DIR"

CMD=(bsub
    -G "$GROUP"
    -J "spurs[1-${N}]%${MAX_CONCURRENT}"
    -q "$QUEUE"
    -n "$CORES"
    -M "$MEM_MB"
    -R "select[mem>=${MEM_MB}] rusage[mem=${MEM_MB}] span[hosts=1]"
    -gpu "num=1:gmem=${GMEM}"
    -o "$LOG_DIR/spurs.%J.%I.out"
    -e "$LOG_DIR/spurs.%J.%I.err"
    "$PYTHON" "$HERE/spurs_scan_one.py"
        --manifest  "$MANIFEST"
        --sequences "$BENCH/seqs/targets.fasta"
        --sifts     "$SIFTS"
        --out-dir   "$OUT_DIR"
        --cache-dir "$CACHE_DIR"
        --device    cuda
)
# NO --index here on purpose. bsub passes this as direct argv with no shell,
# so a literal $LSB_JOBINDEX would arrive unexpanded and argparse would
# reject every task. spurs_scan_one.py reads LSB_JOBINDEX from the
# environment instead, which LSF does set inside the running task.
[[ -n "$OVERWRITE" ]] && CMD+=("$OVERWRITE")

echo "$N targets | queue $QUEUE | -G $GROUP | gpu num=1:gmem=$GMEM | at most $MAX_CONCURRENT at once"
echo "output -> $OUT_DIR"
if (( DRY )); then
    printf 'DRY:'; printf ' %q' "${CMD[@]}"; echo
else
    "${CMD[@]}"
fi
