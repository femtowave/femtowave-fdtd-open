#!/usr/bin/env bash
# Gates registered in STEP3_PROTOCOL.md before step 3 runs.
# One geometry, one mesh per bridge job. Caller checks occupancy and holds flock.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
dx=$1; thickness=$2; radius=$3; prefix=$4
: "${OUT:?}" "${FW:?}" "${JOB_ID:?}"
mkdir -p "$OUT"
python3 "$HERE/step3.py" geometry "$OUT/structure.json" --thickness "$thickness" --radius "$radius"
echo "$JOB_ID" > "$OUT/job.txt"
nvidia-smi --query-gpu=name --format=csv,noheader > "$OUT/gpu.txt"
read -r n p s r g < <(python3 - "$dx" <<'PY'
import sys
d=float(sys.argv[1]); print(*(round(v/d) for v in (300,240,40,100,200)))
PY
)
export FDTD_AUTO_SHUTOFF=1e-8
unset FDTD_SYM_X FDTD_SYM_Y
set +e
"$FW" --scene pbc --structure "$OUT/structure.json" \
  --nx "$n" --ny "$n" --dx-nm "$dx" --dy-nm "$dx" --dz-nm "$dx" --height-um .3 \
  --pml-thickness "$p" --src-from-pml "$s" --src-to-mon "$r" --mon-to-obj "$g" \
  --fmin-thz 299.792458 --fmax-thz 749.481145 --nfreq 1201 \
  --nmax 100000 --nmin-auto 100001 --auto-stop-enabled 1 --map-enabled 0 \
  --checkpoint-every 100000 --output-dir "$OUT/raw" > "$OUT/log.txt" 2>&1
rc=$?
set -e
echo "$rc" > "$OUT/exit.txt"
cp "$OUT/raw/adm_unitcell_spectra_complex.dat" "$OUT/spectra.dat" 2>/dev/null || true
python3 "$HERE/step3.py" judge "$OUT" --prefix "$prefix" > "$OUT/verdicts.txt"
cat "$OUT/verdicts.txt"
