#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python=${CCR_PYTHON:-python3}
gpu=${CCR_GPU:-0}
attempt=${CCR_ATTEMPT:-run01}
nproc=${CCR_JUDGE_WORKERS:-4}
mode=run

usage() {
    cat <<'EOF'
Usage: run.sh [--dry-run] TASK|all
       run.sh [--dry-run] build-mathvista
       run.sh [--dry-run] score-mathvista|score-mathvision|recover-mathvision

Tasks: VizWiz GQA MathVista MathVision ChartQA TextVQA OCRVQA RefCOCO RefCOCO+ RefCOCOg
Task commands run inference and native scoring where local scoring is available.
For math, run the score command separately after inference with the same CCR_ATTEMPT.
The optional offline recovery accepts only the recorded MathVision literal-None case.

Set CCR_WORKSPACE to an external workspace with the VLMEvalKit and InternVL source trees,
LMUData, model directories, and an offline HF cache. Override their locations with
CCR_VLMEVALKIT, CCR_INTERNVL_CHAT, CCR_LMU_DATA, and CCR_HF_CACHE.
The pinned versions of these inputs are listed in runtime_paths.py. Grounding expects
its images and JSONL files in the data layout of the external InternVL checkout.
Use CCR_PYTHON for the prepared Python environment and CCR_GPU for a physical GPU index.
CCR_INTERNVL_OUTPUT sets the writable run directory (default: ./internvl_outputs).
A completed build-mathvista output is picked up by inference at the same path.
Set CCR_MATHVISTA_CHECKPOINT to select a different verified MathVista checkpoint.
Use a fresh CCR_ATTEMPT to avoid overwriting prior output. Math scoring requires
OPENAI_API_KEY and OPENAI_API_BASE for the historical judge model plus network access.
EOF
}

fail() { printf '%s\n' "$*" >&2; exit 2; }

if [[ ${1:-} == --help || ${1:-} == -h || $# -eq 0 ]]; then usage; exit 0; fi
if [[ ${1:-} == --dry-run ]]; then mode=dry; shift; fi
[[ $# -eq 1 ]] || fail 'Specify one task, all, or a stage. See --help.'
[[ $gpu =~ ^[0-9]+$ ]] || fail 'CCR_GPU must be a nonnegative integer.'
[[ $attempt =~ ^[A-Za-z0-9_]+$ && $attempt =~ [A-Za-z0-9] ]] || fail 'CCR_ATTEMPT must contain letters or digits and may contain underscores.'
[[ $nproc =~ ^[1-9][0-9]*$ ]] || fail 'CCR_JUDGE_WORKERS must be positive.'

run() {
    if [[ $mode == dry ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

route() {
    local label=$1 script dataset arm
    case "$label" in
        VizWiz)    script=run_vizwiz.py;           dataset=VizWiz;                arm=all225 ;;
        GQA)       script=run_vqa.py;              dataset=GQA_TestDev_Balanced;  arm=all100 ;;
        MathVista) script=infer_math.py;           dataset=MathVista_MINI;        arm=old_ccr ;;
        MathVision)script=infer_math.py;           dataset=MathVision_MINI;       arm=mlp050 ;;
        ChartQA)   script=run_chart.py;            dataset=;                      arm=all025 ;;
        TextVQA)   script=run_vqa.py;              dataset=TextVQA_VAL;           arm=all025 ;;
        OCRVQA)    script=run_ocrvqa.py;           dataset=OCRVQA_TESTCORE;       arm=all070 ;;
        RefCOCO)   script=run_grounding.py;        dataset=refcoco_val;           arm=all075 ;;
        RefCOCO+)  script=run_grounding_refined.py;dataset=refcoco+_val;          arm=all080 ;;
        RefCOCOg)  script=run_grounding_refined.py;dataset=refcocog_val;          arm=attn020 ;;
        *) fail "Unknown task: $label" ;;
    esac
    local -a args=(--gpu "$gpu" --attempt "$attempt" --arm "$arm")
    if [[ -n $dataset ]]; then args+=(--dataset "$dataset"); fi
    run "$python" -B "$here/$script" "${args[@]}"
}

case "$1" in
    all)
        for task in VizWiz GQA MathVista MathVision ChartQA TextVQA OCRVQA RefCOCO RefCOCO+ RefCOCOg; do
            route "$task"
        done
        ;;
    build-mathvista)
        models=${CCR_INTERNVL_CHAT:-${CCR_WORKSPACE:-$PWD}/MLLMerging_official_latest/InternVL/internvl_chat}
        output=${CCR_MATHVISTA_BUILD_DIR:-${CCR_INTERNVL_OUTPUT:-$PWD/internvl_outputs}/checkpoints/ccr_v4_internvl_math_l05_allmerge}
        if [[ $mode == run && ( -e $output || -L $output ) ]]; then fail "Checkpoint output already exists: $output"; fi
        run "$python" -B "$here/build_ccr_internvl_residual.py" \
            --anchor "$models/merged_model_name" --source "$models/merged_model_lambda05" \
            --output "$output" --scope all_mergeable --alpha 1.0
        ;;
    score-mathvista|score-mathvision)
        case "$1" in
            score-mathvista) dataset=MathVista_MINI ;;
            score-mathvision) dataset=MathVision_MINI ;;
        esac
        run "$python" -B "$here/score_math.py" --task "$dataset" --attempt "$attempt" --nproc "$nproc"
        ;;
    recover-mathvision)
        run "$python" -B "$here/recover_mathvision.py" --attempt "$attempt"
        ;;
    *) route "$1" ;;
esac
