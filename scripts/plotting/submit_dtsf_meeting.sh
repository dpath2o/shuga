#!/bin/bash
set -euo pipefail
SHUGA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNS="${RUNS:-/g/data/gv90/da1339/cice-dirs/runs}"
FIGS="${FIGS:-/g/data/gv90/da1339/GRAPHICAL/LFI-waves-dyntens/meeting-20261218}"
ARCHIVE_ROOT=/g/data/gv90/da1339/afim_output
ARCHIVE_GROUP="$ARCHIVE_ROOT/LFI-waves-dyntens"
BILL_PROJECT="${BILL_PROJECT:-gv90}"
CICE_REPO="${CICE_REPO:-/g/data/gv90/da1339/src/CICE_dyntens}"
STRIDE="${STRIDE:-15}"
REGIONS="${REGIONS:-DML,WIO,EIO,Aus,VOL,AS,BS,WS}"
MAP_START="${MAP_START:-1996-04-01}"
MAP_END="${MAP_END:-1996-11-30}"
CASES=(dtsf-ctrl dtsf-waves-only dtsf-baseline)
mode="${1:---dry-run}"
[[ "$mode" == --dry-run || "$mode" == --submit ]] || { echo "Use --dry-run or --submit"; exit 2; }
static=/g/data/gv90/da1339/afim_output/CICE_0p25_Cgrid_coords.zarr
[[ -d "$static" ]] || { echo "Shared static store absent: $static; initialise serially before parallel conversion"; exit 2; }
# Check expected dates and final completion without reading the full files.
python3 - "$RUNS" "$ARCHIVE_GROUP" <<'PY'
import sys
from pathlib import Path
from datetime import date,timedelta
root=Path(sys.argv[1])
archive=Path(sys.argv[2])
for case in ("dtsf-ctrl","dtsf-waves-only","dtsf-baseline"):
    run=root/case
    files=[run/"history"/f"iceh.{date(1995,1,1)+timedelta(days=i)}.nc" for i in range(731)]
    def present(p): return p.is_file() and p.stat().st_size > 0
    missing=[str(p) for p in files if not present(p) and not present(archive/case/"history"/"daily"/p.name)]
    if missing: raise SystemExit(f"{case}: missing/empty history: {missing[:10]}")
    if (run/"mpi_exit_status.txt").read_text().strip()!="0" or "CICE COMPLETED SUCCESSFULLY" not in (run/"ice_diag.d").read_text():
        raise SystemExit(f"{case}: final completion not verified")
    pointer=(run/"ice.restart_file").read_text().strip().strip("'"+chr(34))
    if Path(pointer).name!="iced.1997-01-01-00000.nc" or not (run/"restart"/Path(pointer).name).is_file():
        raise SystemExit(f"{case}: final restart not verified")
    print(case, "731 nonempty daily files (run or archive), completed, final restart present")
PY
ledger="$FIGS/logs/${SUBMISSION_LEDGER:-submissions.tsv}"
archive_cmd=(python3 "$SHUGA/scripts/admin/archive.py" --runs-root "$RUNS" --archive-root "$ARCHIVE_ROOT" --experiment-group LFI-waves-dyntens --move-history-files --send-to-archive)
if [[ "$mode" == --dry-run ]]; then
    printf '%q ' "${archive_cmd[@]}" >&2; echo >&2
fi
if [[ "$mode" == --submit ]]; then
    mkdir -p "$FIGS/logs" "$FIGS/provenance"
    (set -o noclobber; printf 'phase\tcase\tjob_id\tdependency\n' > "$ledger") || { echo "Submission ledger exists: $ledger"; exit 2; }
    # Stage synchronously: no classification job is submitted until archive checks pass.
    "${archive_cmd[@]}"
    python3 - "$ARCHIVE_GROUP" <<'PY'
from datetime import date, timedelta
from pathlib import Path
import sys
root=Path(sys.argv[1])
for sim in ("dtsf-ctrl","dtsf-waves-only","dtsf-baseline"):
    case=root/sim
    expected=[case/"history"/"daily"/f"iceh.{date(1995,1,1)+timedelta(days=i)}.nc" for i in range(731)]
    expected += [case/"run_metadata"/sim/name for name in ("ice_in","ice_diag.d","ice.restart_file","mpi_exit_status.txt")]
    expected += [case/"restart"/"last"/sim/"iced.1997-01-01-00000.nc"]
    missing=[str(p) for p in expected if not p.is_file() or p.stat().st_size == 0]
    if missing: raise SystemExit(f"{sim}: archive verification failed: {missing[:10]}")
    print(f"{sim}: archive history, metadata and final restart verified")
PY
    git -C "$SHUGA" rev-parse HEAD > "$FIGS/provenance/shuga_commit.txt"
    for sim in "${CASES[@]}"; do
        dst="$FIGS/provenance/$sim"
        mkdir -p "$dst"
        cp -p "$RUNS/$sim/ice_diag.d" "$dst/final.ice_diag.d"
        cp -p "$RUNS/$sim/ice.restart_file" "$RUNS/$sim/mpi_exit_status.txt" "$dst/"
        case_dir="$CICE_REPO/experiments/dtsf/$sim"
        if [[ -d "$case_dir" ]]; then
            cp -p "$case_dir/manifest.json" "$dst/"
            cp -r "$case_dir/segments" "$dst/"
            for f in "$case_dir"/logs/ice_diag.d.segment* "$case_dir"/*.o*; do
                [[ -f "$f" ]] && cp -p "$f" "$dst/"
            done
        fi
    done
fi
submit() {
    local phase="$1" sim="$2" dep="${3:-}" cpu mem wall
    case "$phase" in
      classify) cpu=24; mem=190GB; wall=08:00:00;;
      metrics) cpu=24; mem=256GB; wall=08:00:00;;
      native) cpu=12; mem=96GB; wall=04:00:00;;
      series) cpu=4; mem=32GB; wall=02:00:00;;
      maps) cpu=4; mem=32GB; wall=08:00:00;;
    esac
    local vars="SHUGA=$SHUGA,RUNS=$RUNS,ARCHIVE_GROUP=$ARCHIVE_GROUP,FIGS=$FIGS,PHASE=$phase,SIM=$sim,STRIDE=$STRIDE,REGIONS_SAFE=${REGIONS//,/|},MAP_START=$MAP_START,MAP_END=$MAP_END"
    local cmd=(qsub -P "$BILL_PROJECT" -N "dtsf-${phase}-${sim#dtsf-}" -l "ncpus=$cpu,mem=$mem,walltime=$wall" -o "$FIGS/logs/" -v "$vars")
    [[ -z "$dep" ]] || cmd+=(-W "depend=afterok:$dep")
    cmd+=("$SHUGA/scripts/plotting/dtsf_meeting.pbs")
    if [[ "$mode" == --dry-run ]]; then
        printf '%q ' "${cmd[@]}" >&2; echo >&2
        printf 'plan-%s-%s\n' "$phase" "$sim"
    else
        local id
        id=$("${cmd[@]}") || { echo "Submission failed: $phase $sim" >&2; return 1; }
        printf '%s\t%s\t%s\t%s\n' "$phase" "$sim" "$id" "$dep" >> "$ledger"
        printf 'Submitted %s %s: %s\n' "$phase" "$sim" "$id" >&2
        printf '%s\n' "$id"
    fi
}
class_ids=()
metric_ids=()
for sim in "${CASES[@]}"; do
    class_ids+=("$(submit classify "$sim")")
done
for i in "${!CASES[@]}"; do
    metric_ids+=("$(submit metrics "${CASES[i]}" "${class_ids[i]}")")
done
join_ids() { local IFS=:; echo "$*"; }
submit series all "$(join_ids "${metric_ids[@]}")"
submit native all "$(join_ids "${class_ids[@]}")"
for i in "${!CASES[@]}"; do
    submit maps "${CASES[i]}" "${class_ids[i]}"
done
