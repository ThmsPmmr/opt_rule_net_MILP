#!/usr/bin/env bash
set -euo pipefail

# Runs the MILP approach on one dataset of the paper: all 10 folds, each with the Gurobi seeds 111-120.
#
#   ./run.sh DATASET [--time_limit S] [--model M] [--warm_start_dropout D | --cold_start] [--seeds N] [--jobs N]
#
# DATASET (default time limit in seconds = the one of the paper):
#   binary      breast (300) car-evaluation (300) kr-vs-kp (3600) monk-1 (30) monk-2 (300) monk-3 (300)
#               mushroom (1800) tic-tac-toe (600) vote (120) compas (7200) sick (1200) titanic (3600)
#   multiclass  anneal (3600) balance-scale (300) cmc (7200) soybean (3600) vehicle (7200) vowel (7200)
#   artificial  d01 ... d20: --model basic | advanced | aggregated | sparse (default sparse), --time_limit 120 or 300
#               (default 300)
#   warm start  adult, waveform: --time_limit 300 | 600 | 900 | 1800 | 3600 | 7200, adult also 14400 (default 300),
#               and --warm_start_dropout 0 | 0.3 | 0.5 | 0.7 | 0.9 (default 0), or --cold_start (adult, row "No")
# --seeds N: the seeds 111 ... 110 + N (default 10); --jobs N: parallel runs, one core each (default: all cores).
#
# Results in results/<dataset>_<model>_<time limit>s[_dropout<D> | _cold]/: a log and a JSON file per fold and seed
# (finished ones are skipped when the command is repeated) and summary.csv; the summary is printed at the end.

cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
[[ $# -ge 1 && "$1" != -* ]] || { sed -n '4,19p' "$0" >&2; exit 1; }
dataset="$1"; shift
model=""; time_limit=""; dropout=""; cold=0; n_seeds=10; jobs="$(nproc 2>/dev/null || echo 4)"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --time_limit)         time_limit="$2"; shift 2 ;;
        --model)              model="$2"; shift 2 ;;
        --warm_start_dropout) dropout="$2"; shift 2 ;;
        --cold_start)         cold=1; shift ;;
        --seeds)              n_seeds="$2"; shift 2 ;;
        --jobs)               jobs="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
done

# dataset -> folder, kind of experiment and time limit of the paper
case "$dataset" in
    monk-1)                                  kind=binary;     limit=30 ;;
    vote)                                    kind=binary;     limit=120 ;;
    breast|car-evaluation|monk-2|monk-3)     kind=binary;     limit=300 ;;
    tic-tac-toe)                             kind=binary;     limit=600 ;;
    sick)                                    kind=binary;     limit=1200 ;;
    mushroom)                                kind=binary;     limit=1800 ;;
    kr-vs-kp|titanic)                        kind=binary;     limit=3600 ;;
    compas)                                  kind=binary;     limit=7200 ;;
    balance-scale)                           kind=multiclass; limit=300 ;;
    anneal|soybean)                          kind=multiclass; limit=3600 ;;
    cmc|vehicle|vowel)                       kind=multiclass; limit=7200 ;;
    d0[1-9]|d1[0-9]|d20)                     kind=artificial; limit=300 ;;
    adult)                                   kind=warm;       limit=300; folder=data/binary/adult ;;
    waveform)                                kind=warm;       limit=300; folder=data/multiclass/waveform ;;
    *) echo "unknown dataset: $dataset (see ./run.sh without arguments)" >&2; exit 1 ;;
esac
[[ $kind == warm ]] || folder="data/$kind/$dataset"
time_limit="${time_limit:-$limit}"

# the settings of the experiment
case "$kind" in
    binary|multiclass)
        [[ -z "$model" || "$model" == milp ]] || { echo "$dataset: only --model milp" >&2; exit 1; }
        model=milp; args="--model milp"; tag="" ;;
    artificial)
        model="${model:-sparse}"
        [[ "$model" =~ ^(basic|advanced|aggregated|sparse)$ ]] || { echo "$dataset: --model basic, advanced, aggregated or sparse" >&2; exit 1; }
        args="--model $model --n_rules 20"; tag="" ;;
    warm)
        [[ -z "$model" || "$model" == milp ]] || { echo "$dataset: only --model milp" >&2; exit 1; }
        model=milp
        # settings of this experiment in the paper: those of the comparison tables (on adult, which is noisy, alpha 0.2
        # and free switched-off rules; waveform is not noisy) and exactly RIPPER's rules per class, with and without
        # warm start
        args="--model milp"
        if [[ $cold == 1 ]]; then
            [[ -z "$dropout" ]] || { echo "--cold_start and --warm_start_dropout exclude each other" >&2; exit 1; }
            args="$args --exact_ripper_rules"; tag="_cold"
        else
            dropout="${dropout:-0}"; args="$args --warm_start_dropout $dropout"; tag="_dropout$dropout"
        fi ;;
esac
[[ $kind == warm || ( -z "$dropout" && $cold == 0 ) ]] || { echo "--warm_start_dropout / --cold_start: adult and waveform only" >&2; exit 1; }

[[ -d data ]] || { echo "unpacking data.tar.xz ..."; tar -xJf data.tar.xz; }
[[ -d "$folder" ]] || { echo "folder not found: $folder" >&2; exit 1; }
OUT="results/${dataset}_${model}_${time_limit}s${tag}"
mkdir -p "$OUT"
export PYTHON OUT TIME_LIMIT="$time_limit" MODEL_ARGS="$args"
# one core per run, as in the paper (otherwise numpy's BLAS starts a thread per core in every run)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

run_one() {
    local train="$1" seed="$2"
    local name="${train##*/}"
    local test="${train%/*}/${name/_train_/_test_}"
    local fold="${name##*_train_}"; fold="${fold%.csv}"
    local base="$OUT/fold${fold}_seed${seed}"
    if [[ -s "$base.json" ]]; then echo "exists  fold $fold seed $seed"; return 0; fi
    # shellcheck disable=SC2086
    if "$PYTHON" milp_rule_learning.py --train "$train" --test "$test" --seed "$seed" --time_limit "$TIME_LIMIT" \
            $MODEL_ARGS --result "$base.json" > "$base.log" 2>&1; then
        echo "done    fold $fold seed $seed"
    else
        echo "FAILED  fold $fold seed $seed - see $base.log" >&2
    fi
}
export -f run_one

echo "$dataset: $folder, $args, time limit $time_limit s, seeds 111-$((110 + n_seeds)), $jobs parallel runs -> $OUT"
for train in "$folder"/*_train_*.csv; do
    for ((s = 111; s < 111 + n_seeds; s++)); do printf '%s\0%s\0' "$train" "$s"; done
done | xargs -0 -n 2 -P "$jobs" bash -c 'run_one "$@"' _

"$PYTHON" summarize_results.py "$OUT"
