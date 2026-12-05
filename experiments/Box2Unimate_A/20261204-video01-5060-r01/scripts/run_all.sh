#!/usr/bin/env bash
set -uo pipefail
cd -- "$(dirname -- "$0")/.." || exit 1
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
python=/home/felix/miniconda3/envs/unimate/bin/python
mkdir -p logs reports
run_stage() {
    local name=$1
    shift
    local rc
    {
        printf 'RUN_START %s %s\n' "$(date -Iseconds)" "$name"
        "$@"
        rc=$?
        printf 'RUN_END %s %s exit=%s\n' "$(date -Iseconds)" "$name" "$rc"
    } >> "logs/${name}_runner.log" 2>&1
    return "$rc"
}
verify() {
    "$python" scripts/verify_all.py "$@" 2>&1 | tee -a logs/verify_all.log
}
status() {
    "$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "logs/$1_status.json"
}
main() {
    local stage state rc=0
    for stage in m0 m1 m2 m3 smoke m4 m5 m6; do
        state=$(status "$stage") || state=MISSING
        printf '%s %s (preserved historical stage)\n' "$stage" "$state"
        [[ "$state" == PASS ]] || rc=1
    done
    if [[ -e logs/m7_status.json && -s metrics.csv && -s reports/M7_REPORT.md ]]; then
        state=$(status m7) || state=INVALID
        printf 'm7 %s (saved result)\n' "$state"
        [[ "$state" == PASS ]] || rc=1
    else
        run_stage m7 "$python" scripts/m7_metrics.py || rc=1
    fi
    run_stage m8 verify "$@" || rc=1
    return "$rc"
}
{
    printf 'RUN_START %s\n' "$(date -Iseconds)"
    main "$@"
    rc=$?
    printf 'RUN_END %s exit=%s\n' "$(date -Iseconds)" "$rc"
} >>logs/run_all.log 2>&1
exit "$rc"
