#!/bin/bash
# Benchmark HDF5 conversion, or restart only the cancelled DTSF baseline chain.
set -euo pipefail
SHUGA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FIGS="${FIGS:-/g/data/gv90/da1339/GRAPHICAL/LFI-waves-dyntens/meeting-20261218}"
ARCHIVE_GROUP="${ARCHIVE_GROUP:-/g/data/gv90/da1339/afim_output/LFI-waves-dyntens}"
PROJECT="${BILL_PROJECT:-gv90}"
WORKERS="${CONVERSION_WORKERS:-4}"
MEMORY="${CONVERSION_WORKER_MEMORY:-35GiB}"
ENGINE="${NETCDF_ENGINE:-netcdf4}"
CHUNKS="${CONVERSION_CHUNKS_TIME:-7}"
mode="${1:---benchmark}"
[[ "$mode" == --benchmark || "$mode" == --resume ]] || { echo "Use --benchmark or --resume" >&2; exit 2; }
mkdir -p "$FIGS/logs"
vars="SHUGA=$SHUGA,FIGS=$FIGS,ARCHIVE_GROUP=$ARCHIVE_GROUP,SIM=dtsf-baseline,CONVERSION_WORKERS=$WORKERS,CONVERSION_WORKER_MEMORY=$MEMORY,NETCDF_ENGINE=$ENGINE,CONVERSION_CHUNKS_TIME=$CHUNKS"
pbs="$SHUGA/scripts/plotting/dtsf_meeting.pbs"
if [[ "$mode" == --benchmark ]]; then
    qsub -P "$PROJECT" -N dtsf-hdf5-bench -l ncpus=24,mem=190GB,walltime=01:00:00 -o "$FIGS/logs/" -v "$vars,PHASE=benchmark" "$pbs"
    exit
fi
# Verify the original archive, including the full date range needed for
# classification (conversion skips completed groups, not classification dates).
python3 - "$ARCHIVE_GROUP/dtsf-baseline/history/daily" <<'PY'
from datetime import date, timedelta
from pathlib import Path
import sys
root = Path(sys.argv[1])
expected = [root / f"iceh.{date(1995, 1, 1) + timedelta(days=i)}.nc" for i in range(731)]
missing = [str(p) for p in expected if not p.is_file() or p.stat().st_size == 0]
if missing:
    raise SystemExit(f"Baseline archive incomplete: {missing[:10]}")
print("Verified 731 original baseline daily NetCDF files")
PY
# A fresh ledger prevents accidentally double-submitting the resumed chain.
ledger="$FIGS/logs/${RESUME_LEDGER:-submissions-baseline-resume.tsv}"
(set -o noclobber; printf 'phase\tcase\tjob_id\tdependency\n' > "$ledger") || { echo "Ledger already exists: $ledger" >&2; exit 2; }
submit() {
    local phase="$1" sim="$2" resources="$3" dep="${4:-}" id
    local jobvars="${vars/SIM=dtsf-baseline/SIM=$sim}"
    local cmd=(qsub -P "$PROJECT" -N "dtsf-$phase-${sim#dtsf-}" -l "$resources" -o "$FIGS/logs/" -v "$jobvars,PHASE=$phase")
    [[ -z "$dep" ]] || cmd+=(-W "depend=afterok:$dep")
    id=$("${cmd[@]}" "$pbs")
    printf '%s\t%s\t%s\t%s\n' "$phase" "$sim" "$id" "$dep" >> "$ledger"
    printf 'Submitted %s %s: %s\n' "$phase" "$sim" "$id" >&2
    printf '%s\n' "$id"
}
class_id=$(submit classify dtsf-baseline ncpus=24,mem=190GB,walltime=08:00:00)
metrics_id=$(submit metrics dtsf-baseline ncpus=24,mem=256GB,walltime=08:00:00 "$class_id")
submit maps dtsf-baseline ncpus=4,mem=32GB,walltime=08:00:00 "$class_id"
# For comparative jobs, do not depend on a cancelled/failed historical job.
# If a caller supplies successful or active control/waves prerequisites, add
# active IDs to the dependency, omitting already-successful jobs.
comparative_dep() {
    local dep="$1" id info state status
    shift
    for id in "$@"; do
        [[ -n "$id" ]] || { echo "Comparative prerequisite ID not supplied" >&2; return 1; }
        info=$(qstat -xf "$id") || return 1
        state=$(awk '$1=="job_state" && $2=="=" {print $3}' <<< "$info")
        status=$(awk '$1=="Exit_status" && $2=="=" {print $3}' <<< "$info")
        case "$state" in
            F) [[ "$status" == 0 ]] || { echo "Prerequisite $id finished unsuccessfully ($status)" >&2; return 1; };;
            Q|H|R|W|T|S|E) dep="$dep:$id";;
            *) echo "Could not verify prerequisite $id ($state)" >&2; return 1;;
        esac
    done
    printf '%s\n' "$dep"
}
if dep=$(comparative_dep "$class_id" "${CTRL_CLASS_ID:-}" "${WAVES_CLASS_ID:-}"); then
    submit native all ncpus=12,mem=96GB,walltime=04:00:00 "$dep"
else
    echo "Native comparison not submitted: verify control and waves classification jobs." >&2
fi
if dep=$(comparative_dep "$metrics_id" "${CTRL_METRICS_ID:-}" "${WAVES_METRICS_ID:-}"); then
    submit series all ncpus=4,mem=32GB,walltime=02:00:00 "$dep"
else
    echo "Series comparison not submitted: verify control and waves metrics jobs." >&2
fi
