#!/bin/bash
# Plotting-only workflow using existing classified/metric stores. No archive,
# conversion, classification or metrics writes. Monthly map jobs are restartable.
set -euo pipefail
SHUGA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FIGS="${FIGS:-/g/data/gv90/da1339/GRAPHICAL/LFI-waves-dyntens/meeting-20261218}"
PLOT_ROOT="${PLOT_ROOT:-$FIGS/pygmt-v2}"
BILL_PROJECT="${BILL_PROJECT:-gv90}"
QUEUE="${QUEUE:-normalbw}"
REGIONS="${REGIONS:-DML,WIO,EIO,Aus,VOL,AS,BS,WS}"
FIELDS="${FIELDS:-}"
FPS="${FPS:-12}"
NATIVE_DEFAULT="$FIGS/pygmt/native_thickness_volume.csv"
[[ -s "$NATIVE_DEFAULT" ]] || NATIVE_DEFAULT="$FIGS/native_thickness_volume.csv"
NATIVE_CSV="${NATIVE_CSV:-$NATIVE_DEFAULT}"
mode="${1:---dry-run}"
case "$mode" in --dry-run|--submit|--pilot|--pilot-dry-run) ;; *) echo "Use --dry-run, --submit, --pilot-dry-run or --pilot" >&2; exit 2;; esac
pilot=0; dry=0
[[ "$mode" == --pilot || "$mode" == --pilot-dry-run ]] && pilot=1
[[ "$mode" == --dry-run || "$mode" == --pilot-dry-run ]] && dry=1
CASES=(dtsf-ctrl dtsf-waves-only dtsf-baseline)
# When selecting fields, don't submit a case with no applicable daily fields.
case_has_fields() {
    [[ -z "$FIELDS" ]] && return 0
    local sim="$1" field
    for field in ${FIELDS//,/ }; do
        case "$field" in
          aice|hi|strength|divu|shear|FIC|FIHI_TS|FIHI_ice) return 0;;
          fsdrad|wave_sig_ht) [[ "$sim" != dtsf-ctrl ]] && return 0;;
          ktens_eff|dtens_flarge) [[ "$sim" == dtsf-baseline ]] && return 0;;
        esac
    done
    return 1
}
if (( pilot )); then REGIONS="${PILOT_REGIONS:-Aus}"; fi
if (( !dry )); then
    mkdir -p "$FIGS/logs" "$PLOT_ROOT"
    ledger="$FIGS/logs/plotting-v2-$(date +%Y%m%d-%H%M%S)-$$.tsv"
    printf 'phase\tcase\tstart\tend\tjob_id\tdependency\n' > "$ledger"
fi
submit() {
    local phase="$1" sim="$2" start="$3" end="$4" dep="${5:-}" cpu mem wall
    case "$phase" in
      series|native-cached) cpu=2; mem=16GB; wall=01:00:00;;
      maps) cpu=4; mem=32GB; wall=08:00:00;;
      fip) cpu=4; mem=32GB; wall=02:00:00;;
      animations) cpu=4; mem=32GB; wall=08:00:00;;
    esac
    if (( pilot )) && [[ "$phase" == maps ]]; then wall=01:00:00; fi
    local job_regions="$REGIONS"
    [[ "$phase" == series || "$phase" == native-cached ]] && job_regions="${TS_REGIONS:-DML,WIO,EIO,Aus,VOL,AS,BS,WS}"
    local vars="SHUGA=$SHUGA,FIGS=$FIGS,PLOT_ROOT=$PLOT_ROOT,PHASE=$phase,SIM=$sim,STRIDE=1,REGIONS_SAFE=${job_regions//,/|},MAP_FIELDS_SAFE=${FIELDS//,/|},MAP_START=$start,MAP_END=$end,FPS=$FPS,NATIVE_CSV=$NATIVE_CSV"
    local jobname="dtsf-$phase-${sim#dtsf-}-${start:5:2}"
    local cmd=(qsub -P "$BILL_PROJECT" -q "$QUEUE" -N "$jobname" -l "ncpus=$cpu,mem=$mem,walltime=$wall" -o "$FIGS/logs/" -v "$vars")
    [[ -z "$dep" ]] || cmd+=(-W "depend=afterok:$dep")
    cmd+=("$SHUGA/scripts/plotting/dtsf_meeting.pbs")
    if (( dry )); then
        printf '%q ' "${cmd[@]}" >&2; echo >&2
        printf 'plan-%s-%s-%s\n' "$phase" "$sim" "$start"
    else
        local id
        id=$("${cmd[@]}") || { echo "Submission failed: $phase $sim $start" >&2; return 1; }
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$phase" "$sim" "$start" "$end" "$id" "$dep" >> "$ledger"
        printf 'Submitted %s %s %s: %s\n' "$phase" "$sim" "$start" "$id" >&2
        printf '%s\n' "$id"
    fi
}
submit series all 1996-01-01 1996-12-31
if [[ -s "$NATIVE_CSV" ]]; then
    submit native-cached all 1996-01-01 1996-12-31
else
    echo "Native cache absent: $NATIVE_CSV (stored SHUGA metrics still plotted)" >&2
fi
if (( pilot )); then
    for sim in "${CASES[@]}"; do
        if case_has_fields "$sim"; then submit maps "$sim" 1996-06-15 1996-06-15; fi
        submit fip "$sim" 1996-01-01 1996-12-31
    done
    exit 0
fi
# 1996 is a leap year. Monthly jobs avoid a single huge map job.
month_days=(31 29 31 30 31 30 31 31 30 31 30 31)
for sim in "${CASES[@]}"; do
    submit fip "$sim" 1996-01-01 1996-12-31
    if ! case_has_fields "$sim"; then continue; fi
    map_ids=()
    for i in "${!month_days[@]}"; do
        printf -v month '%02d' "$((i+1))"
        map_ids+=("$(submit maps "$sim" "1996-$month-01" "1996-$month-${month_days[i]}")")
    done
    deps="$(IFS=:; echo "${map_ids[*]}")"
    submit animations "$sim" 1996-01-01 1996-12-31 "$deps"
done
