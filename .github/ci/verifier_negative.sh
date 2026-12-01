#!/usr/bin/env bash
# CI (no GPU): negative tests of every comparison tool (item B5).
#
# Why: the float-flip layer gate of tools/verify.sh once compared two EMPTY outputs and passed. A comparison that has
# nothing to compare, or that compares two equally broken files, must never be a pass. Every tool below is fed
# synthetic files and must
#   FAIL (non-zero exit, with a message) on: missing file, empty file, header-only file, NaN / inf in a data column,
#       first-column (frequency / wavelength) mismatch, different row counts, an extra column, a value out of tolerance
#   PASS on identical (good) files.
# Bad files are tried on the candidate side and, where a bit-identity check could be fooled, on BOTH sides at once
# ("both:" rows: two identical broken files).
#
# The shell verifiers run unchanged through their real entry points: CUDA points at a fake nvcc that writes a
# wrapper around .github/ci/vneg/fakebin.py, and that stand-in writes prepared outputs instead of simulating.
# The tolerances are the tools' own; nothing here sets or loosens one.
#
#   .github/ci/verifier_negative.sh            exit 0 when every row has the wanted verdict, 1 otherwise
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD; V=$ROOT/.github/ci/vneg
W=$(mktemp -d "${TMPDIR:-/tmp}/vneg.XXXXXX"); trap 'rm -rf "$W"' EXIT
MK() { python3 "$V/mkdata.py" "$@"; }
GOLD=$ROOT/tests/golden_openspace; FAST=$ROOT/tests/fast_openspace
nwrong=0; nrow=0
# A failing tool must say why: its output has to contain one of these words.
MSGRE='needs|FAIL|CANNOT JUDGE|VOID|RED|DIFFERENT|invalid|missing|bad data|differ|cannot|unexpected|not found|no output|usage|TOOTH|broken|reference'

# check <tool> <case> <pass|fail> <command...>
check() {
  local tool=$1 cs=$2 want=$3; shift 3
  local out rc got verdict last
  out=$("$@" 2>&1); rc=$?
  [ $rc -eq 0 ] && got=pass || got=fail
  verdict=ok
  [ "$got" = "$want" ] || verdict=WRONG
  if [ "$want" = fail ] && [ $rc -ne 0 ] && ! grep -qiE "$MSGRE" <<< "$out"; then verdict=WRONG; fi
  # the line to show: the verdict line of a shell verifier, else its first red / void line, else the tool's last line
  last=$(grep -E 'RESULT' <<< "$out" | tail -1)
  [ -n "$last" ] || last=$(grep -E '\[(RED|VOID|FAIL)\]|run failed' <<< "$out" | head -1)
  [ -n "$last" ] || last=$(grep -v '^ *$' <<< "$out" | tail -1)
  last=$(sed 's/^ *//' <<< "$last" | cut -c1-100)
  printf '  %-5s %-17s %-22s want %-4s rc=%-2s %s\n' "$verdict" "$tool" "$cs" "$want" "$rc" "$last"
  nrow=$((nrow+1))
  if [ $verdict = WRONG ]; then nwrong=$((nwrong+1)); sed 's/^/        | /' <<< "$out" | tail -12; fi
}
want_of() { [ "$1" = ident ] || [ "$1" = frqnoise ] && echo pass || echo fail; }

# mutate <kind> <good file> <out> <col> <tol-amount>: 'missing' leaves <out> absent
mutate() { rm -f "$3"; [ "$1" = missing ] || MK mutate "$1" "$2" "$3" "${4:-}" "${5:-}"; }

# ---- fake nvcc: writes a one-line wrapper around fakebin.py (the flags are embedded, so builds with different flags
#      differ byte-wise, as verify_accuracy.sh's T-bug check requires) ----
mkdir -p "$W/cuda/bin"
cat > "$W/cuda/bin/nvcc" <<'SH'
#!/usr/bin/env bash
out=""; prev=""; for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done
[ -n "$out" ] || { echo "fake nvcc: no -o" >&2; exit 1; }
printf '#!/usr/bin/env bash\n# fake femtowave binary; flags: %s\nexec python3 "$FAKE_BIN_PY" "$(basename "$0")" "$@"\n' "$*" > "$out"
chmod +x "$out"
SH
chmod +x "$W/cuda/bin/nvcc"
export FAKE_BIN_PY=$V/fakebin.py
: > "$W/src.cu"
fakebin() { printf '#!/usr/bin/env bash\nexec python3 "$FAKE_BIN_PY" "$(basename "$0")" "$@"\n' > "$1"; chmod +x "$1"; }

STD="missing empty header nan inf nanf freq rows col ragged tol ident"
BOTH="empty header nan inf"

echo "== tools/absdiff.py (accuracy-gate comparator; tolerances 1e-6 / 1e-5 as registered in verify_accuracy.sh)"
A=$W/absdiff; mkdir -p "$A"; B=$GOLD/dielectric_r40_g140.dat
for k in $STD; do mutate $k "$B" "$A/c.dat" 2 1e-5
  check absdiff "cmp $k" "$(want_of $k)" python3 tools/absdiff.py cmp "$A/c.dat" "$B" 1e-6; done
for k in $BOTH; do mutate $k "$B" "$A/c.dat" 2 0; cp "$A/c.dat" "$A/b.dat"
  check absdiff "cmp both:$k" fail python3 tools/absdiff.py cmp "$A/c.dat" "$A/b.dat" 1e-6; done
check absdiff "cmp missing ref" fail python3 tools/absdiff.py cmp "$B" "$A/nonexistent.dat" 1e-6
N0=$GOLD/vacuum_r40_g140.dat
for k in missing empty header nan inf nanf ragged tol ident; do mutate $k "$N0" "$A/n.dat" 2 1e-4
  check absdiff "null $k" "$(want_of $k)" python3 tools/absdiff.py null "$A/n.dat" 1e-5; done
for k in missing empty header nan ident; do mutate $k "$B" "$A/s.dat" 2 0
  check absdiff "selftest $k" "$(want_of $k)" python3 tools/absdiff.py selftest "$A/s.dat" 1e-6; done

echo "== tools/tmm_gate.py (PBC slab vs analytic TMM; tolerance 2e-3 as in verify_pbc_tmm.sh)"
T=$W/tmm; mkdir -p "$T"; MK tmmspec "$T/good.dat"; MK tmmspec "$T/far.dat" 0.01
MK tmmspec "$T/c4.dat" 0.004; MK tmmspec "$T/c1.dat" 0.001
for k in missing empty header nan inf nanf freq frqnoise rows ragged tol ident; do mutate $k "$T/good.dat" "$T/x.dat" 1 5e-3
  check tmm_gate "tmm $k" "$(want_of $k)" python3 tools/tmm_gate.py tmm "$T/x.dat" 2e-3; done
MK mutate nan "$T/good.dat" "$T/x.dat" 3; check tmm_gate "tmm nan(A_P col)" fail python3 tools/tmm_gate.py tmm "$T/x.dat" 2e-3
for k in missing empty header nan ident; do mutate $k "$T/far.dat" "$T/x.dat" 1 0
  check tmm_gate "rev $k" "$(want_of $k)" python3 tools/tmm_gate.py rev "$T/x.dat" 2e-3; done
check tmm_gate "rev within tol" fail python3 tools/tmm_gate.py rev "$T/good.dat" 2e-3
for k in $STD frqnoise; do mutate $k "$T/good.dat" "$T/x.dat" 1 5e-3
  check tmm_gate "pair $k" "$(want_of $k)" python3 tools/tmm_gate.py pair "$T/x.dat" "$T/good.dat" 2e-3; done
MK mutate nan "$T/good.dat" "$T/x.dat" 3; check tmm_gate "pair nan(A_P col)" fail python3 tools/tmm_gate.py pair "$T/x.dat" "$T/good.dat" 2e-3
for k in $BOTH; do mutate $k "$T/good.dat" "$T/x.dat" 1 0; cp "$T/x.dat" "$T/y.dat"
  check tmm_gate "pair both:$k" fail python3 tools/tmm_gate.py pair "$T/x.dat" "$T/y.dat" 2e-3; done
for k in missing empty header nan ident; do mutate $k "$T/c1.dat" "$T/x.dat" 1 0
  check tmm_gate "ratio $k" "$(want_of $k)" python3 tools/tmm_gate.py ratio "$T/c4.dat" "$T/x.dat" 3 5; done

echo "== tools/o4gate.py (pbc-oblique R/T gates; band 0-50 deg)"
O=$W/o4; mkdir -p "$O"; MK o4file "$O/good.dat"; L=199.5,224.5,2.25
# columns: 0 omega, 3 theta, 4 R, 5 T, 6 R+T
o4cases() {  # o4cases <mode> <kinds...>
  local mode=$1; shift
  for k in "$@"; do
    local kk=$k col=4
    case $k in nanT) kk=nan; col=5;; infT) kk=inf; col=5;; nantheta) kk=nan; col=3;; nanRT) kk=nan; col=6;; nanR) kk=nan; col=4;; esac
    [ $mode = cons ] && [ $k = tol ] && col=6
    mutate $kk "$O/good.dat" "$O/x.dat" $col 0.05
    case $mode in
      dtmm) check o4gate "dtmm $k" "$(want_of $k)" python3 tools/o4gate.py dtmm "$O/x.dat" s 50 1e-6 $L ;;
      pair) check o4gate "pair $k" "$(want_of $k)" python3 tools/o4gate.py pair "$O/x.dat" "$O/good.dat" 50 1e-6 ;;
      cons) check o4gate "cons $k" "$(want_of $k)" python3 tools/o4gate.py cons "$O/x.dat" 50 1e-6 ;;
    esac
  done
}
o4cases dtmm missing empty header nan nanT infT nantheta ragged tol ident
o4cases pair missing empty header nan nanT infT nanf nantheta freq rows col ragged tol ident
o4cases cons missing empty header nanRT nanR nantheta ragged tol ident
for k in empty header nanT infT; do kk=${k%T}; mutate $kk "$O/good.dat" "$O/x.dat" 5 0; cp "$O/x.dat" "$O/y.dat"
  check o4gate "pair both:$k" fail python3 tools/o4gate.py pair "$O/x.dat" "$O/y.dat" 50 1e-6; done

echo "== tools/verify.sh (open-space bit identity + float-flip layer gate; fake nvcc and binaries)"
# fast-tier keys: <tag>_<nmax>_<scene>_<gridN>
declare -A VK=([vrf_1000_1_100]=drude_g100 [vrf_1000_3_100]=dielectric_g100 [vrf_1000_4_100]=vacuum_g100 [vrf_1000_1_140]=drude_g140)
vsetup() {  # fresh fake outputs (= the fast reference) and a fresh reference copy
  rm -rf "$W/vf" "$W/vref" "$W/vrun"; mkdir -p "$W/vf" "$W/vref" "$W/vrun"
  for key in "${!VK[@]}"; do cp "$FAST/${VK[$key]}.dat" "$W/vf/$key.dat"; cp "$FAST/${VK[$key]}.dat" "$W/vref/"; done
  printf 'PLRC: chi0=1.25e-03 dchi0=-3.5e-07\nstability margin 0.42\n' > "$W/vf/vrf_200_1_100.out"
  cp "$W/vf/vrf_200_1_100.out" "$W/vf/flip_200_1_100.out"
}
vrun() { ( cd "$W/vrun" && FAKE_DIR=$W/vf CUDA=$W/cuda bash "$ROOT/tools/verify.sh" "$W/src.cu" --ref "$W/vref" --label neg ); }
for k in $STD; do vsetup; mutate $k "$FAST/drude_g100.dat" "$W/vf/vrf_1000_1_100.dat" 2 1e-12
  check verify.sh "$k" "$(want_of $k)" vrun; done
for k in $BOTH nanf ragged; do vsetup; mutate $k "$FAST/drude_g100.dat" "$W/vf/vrf_1000_1_100.dat" 2 0
  cp "$W/vf/vrf_1000_1_100.dat" "$W/vref/drude_g100.dat"; check verify.sh "both:$k" fail vrun; done
vsetup; rm "$W/vref/drude_g100.dat"; check verify.sh "missing ref file" fail vrun
vsetup; rm "$W/vref/"*.dat;          check verify.sh "ref dir w/o files" fail vrun
vsetup; : > "$W/vf/flip_200_1_100.out"; check verify.sh "flip: float silent" fail vrun
vsetup; rm "$W/vf/"*.out;             check verify.sh "flip: both silent" fail vrun
vsetup; sed -i 's/0.42/0.43/' "$W/vf/flip_200_1_100.out"; check verify.sh "flip: coeff differs" fail vrun

echo "== tools/verify_pbc.sh (PBC bit identity of spectra + monitors; fake nvcc and binaries)"
psetup() {
  rm -rf "$W/pf" "$W/pref" "$W/prun"; mkdir -p "$W/pf" "$W/pref" "$W/prun"
  cp "$ROOT/tests/golden_pbc/spectra.dat" "$W/pf/pbc_dx20.dat"; cp "$ROOT/tests/golden_pbc/monitors.dat" "$W/pf/pbc_dx20.mon"
  cp "$ROOT/tests/golden_pbc/spectra.dat" "$ROOT/tests/golden_pbc/monitors.dat" "$W/pref/"
}
prun() { ( cd "$W/prun" && FAKE_DIR=$W/pf CUDA=$W/cuda bash "$ROOT/tools/verify_pbc.sh" "$W/src.cu" --ref "$W/pref" --label neg ); }
for k in $STD; do psetup; mutate $k "$ROOT/tests/golden_pbc/spectra.dat" "$W/pf/pbc_dx20.dat" 1 1e-6
  check verify_pbc.sh "$k" "$(want_of $k)" prun; done
for k in $BOTH nanf; do psetup; mutate $k "$ROOT/tests/golden_pbc/spectra.dat" "$W/pf/pbc_dx20.dat" 1 0
  cp "$W/pf/pbc_dx20.dat" "$W/pref/spectra.dat"; check verify_pbc.sh "both:$k" fail prun; done
psetup; rm "$W/pf/pbc_dx20.mon"; check verify_pbc.sh "monitors missing" fail prun
psetup; rm "$W/pf/pbc_dx20.mon" "$W/pref/monitors.dat"; check verify_pbc.sh "both:monitors missing" fail prun
psetup; rm "$W/pf/pbc_dx20.dat" "$W/pref/spectra.dat"; check verify_pbc.sh "both:spectra missing" fail prun
psetup; mutate empty "$ROOT/tests/golden_pbc/monitors.dat" "$W/pf/pbc_dx20.mon"; cp "$W/pf/pbc_dx20.mon" "$W/pref/monitors.dat"
check verify_pbc.sh "both:monitors empty" fail prun
psetup; rm "$W/pref/spectra.dat"; check verify_pbc.sh "missing ref file" fail prun
# speed gate run length (--min-run-ms): identical fake candidate and baseline, each run sleeping FAKE_SLEEP_MS
pspeed() { local sl=$1; shift; ( cd "$W/prun" && FAKE_SLEEP_MS=$sl FAKE_DIR=$W/pf CUDA=$W/cuda \
  bash "$ROOT/tools/verify_pbc.sh" "$W/src.cu" --baseline "$W/src.cu" --ref "$W/pref" --label neg --rounds 3 "$@" ); }
psetup; check verify_pbc.sh "speed: default floor, runs ~0 ms" fail pspeed 0
psetup; check verify_pbc.sh "speed: --min-run-ms 2000, runs 2100 ms" pass pspeed 2100 --min-run-ms 2000
psetup; check verify_pbc.sh "speed: --min-run-ms 3000, runs 2100 ms" fail pspeed 2100 --min-run-ms 3000
psetup; check verify_pbc.sh "speed: --min-run-ms below the floor" fail pspeed 0 --min-run-ms 1000
psetup; check verify_pbc.sh "speed: --min-run-ms not a number" fail pspeed 0 --min-run-ms 76s
# #65: the speed numbers go through a per-run directory. Stale read-only files at the old fixed /tmp names (left by
# another user on a shared machine) must not turn a void run into PASS; an unwritable TMPDIR gives CANNOT JUDGE, not PASS.
# Files at those names owned by this user (left by an earlier run) are replaced; files of another user are left as they
# are (they already are stale and unwritable, which is the case under test). Only files created here are removed.
made=""
for fv in /tmp/_vpbc_delta:0.0000 /tmp/_vpbc_base:99999.0; do
  f=${fv%%:*}; v=${fv##*:}
  { [ -e "$f" ] && [ ! -O "$f" ]; } && continue
  rm -f -- "$f"; echo "$v" > "$f" && chmod 444 "$f" && made="$made $f"
done
psetup; check verify_pbc.sh "speed: stale /tmp files" fail pspeed 0
for f in $made; do rm -f -- "$f"; done
if [ "$(id -u)" -ne 0 ]; then   # root can write anywhere, so the unwritable-TMPDIR case cannot be set up as root
  mkdir -p "$W/rotmp"; chmod 555 "$W/rotmp"
  psetup; TMPDIR=$W/rotmp check verify_pbc.sh "speed: TMPDIR unwritable" fail pspeed 2100 --min-run-ms 2000
  chmod 755 "$W/rotmp"
fi

echo "== tools/verify_accuracy.sh (chunked vs running |C-B| <= 1e-6, vacuum null <= 1e-5; fake nvcc and binaries)"
asetup() {
  rm -rf "$W/af" "$W/arun"; mkdir -p "$W/af" "$W/arun"
  for p in acc64 acc32; do for be in running chunked; do
    cp "$GOLD/dielectric_r40_g140.dat"          "$W/af/${p}_30000_3_140_$be.dat"
    cp "$GOLD/drude_r40_truncated_NEGATIVE.dat" "$W/af/${p}_30000_1_140_$be.dat"
    cp "$GOLD/vacuum_r40_g140.dat"              "$W/af/${p}_30000_4_140_$be.dat"; done; done
  MK mutate tol "$GOLD/drude_r40_truncated_NEGATIVE.dat" "$W/af/accbug_30000_1_140_chunked.dat" 1 1e-5   # the shifted-W tooth
}
arun() { ( cd "$W/arun" && FAKE_DIR=$W/af CUDA=$W/cuda bash "$ROOT/tools/verify_accuracy.sh" "$W/src.cu" --label neg ); }
C=$W/af/acc64_30000_1_140_chunked.dat
for k in $STD; do asetup; mutate $k "$GOLD/drude_r40_truncated_NEGATIVE.dat" "$C" 2 1e-5
  check verify_accuracy "$k" "$(want_of $k)" arun; done
for k in $BOTH; do asetup; mutate $k "$GOLD/drude_r40_truncated_NEGATIVE.dat" "$C" 2 0
  cp "$C" "$W/af/acc64_30000_1_140_running.dat"; check verify_accuracy "both:$k" fail arun; done
asetup; MK mutate tol "$GOLD/vacuum_r40_g140.dat" "$W/af/acc32_30000_4_140_running.dat" 2 1e-4
check verify_accuracy "null out of tol" fail arun
asetup; cp "$GOLD/drude_r40_truncated_NEGATIVE.dat" "$W/af/accbug_30000_1_140_chunked.dat"
check verify_accuracy "T-bug does not bite" fail arun

echo "== tools/verify_pbc_tmm.sh (PBC slab vs TMM, fp32 / fp64 <= 2e-3, 80 nm must exceed; fake binaries)"
tsetup() {
  rm -rf "$W/tt" "$W/tf"; mkdir -p "$W/tt/bin" "$W/tf"; cp -r "$ROOT/tools" "$W/tt/"
  fakebin "$W/tt/bin/femtowave"; fakebin "$W/tt/bin/femtowave_fp64"
  cp "$T/good.dat" "$W/tf/femtowave_dx20.dat"; cp "$T/good.dat" "$W/tf/femtowave_fp64_dx20.dat"; cp "$T/far.dat" "$W/tf/femtowave_fp64_dx80.dat"
}
trun() { FAKE_DIR=$W/tf bash "$W/tt/tools/verify_pbc_tmm.sh"; }
for k in missing empty header nan inf nanf freq rows ragged tol ident; do tsetup; mutate $k "$T/good.dat" "$W/tf/femtowave_dx20.dat" 1 5e-3
  check verify_pbc_tmm "T-32 $k" "$(want_of $k)" trun; done
tsetup; cp "$T/good.dat" "$W/tf/femtowave_fp64_dx80.dat"; check verify_pbc_tmm "T-rev within tol" fail trun
tsetup; echo 1 > "$W/tf/femtowave_fp64_dx20.rc"; check verify_pbc_tmm "T-64 run fails" fail trun

echo "== tools/run_acceptance.sh (wrapper: fixed --ref per mode, exit code passed through; fake nvcc and binaries)"
rsetup() {
  rm -rf "$W/ra" "$W/rf"; mkdir -p "$W/ra/bin" "$W/rf"; cp -r "$ROOT/tools" "$ROOT/tests" "$W/ra/"
  for key in "${!VK[@]}"; do cp "$FAST/${VK[$key]}.dat" "$W/rf/$key.dat"; done
  printf 'PLRC: chi0=1.25e-03 dchi0=-3.5e-07\n' > "$W/rf/vrf_200_1_100.out"; cp "$W/rf/vrf_200_1_100.out" "$W/rf/flip_200_1_100.out"
  cp "$GOLD/vacuum_r40_g140.dat" "$W/rf/vrf_30000_4_140.dat"; cp "$GOLD/dielectric_r40_g140.dat" "$W/rf/vrf_30000_3_140.dat"
  cp "$GOLD/drude_r40_g140_long.dat" "$W/rf/vrf_150000_1_140.dat"; cp "$GOLD/drude_r40_truncated_NEGATIVE.dat" "$W/rf/vrf_30000_1_140.dat"
  cp "$ROOT/tests/golden_pbc_plrc/spectra.dat" "$W/rf/pbc_dx20.dat"; cp "$ROOT/tests/golden_pbc_plrc/monitors.dat" "$W/rf/pbc_dx20.mon"
  fakebin "$W/ra/bin/femtowave"; fakebin "$W/ra/bin/femtowave_fp64"
  cp "$T/good.dat" "$W/rf/femtowave_dx20.dat"; cp "$T/good.dat" "$W/rf/femtowave_fp64_dx20.dat"; cp "$T/far.dat" "$W/rf/femtowave_fp64_dx80.dat"
}
rrun() { FAKE_DIR=$W/rf CUDA=$W/cuda bash "$W/ra/tools/run_acceptance.sh" "$@"; }
rsetup; check run_acceptance "fast ident" pass rrun fast "$W/src.cu"
rsetup; MK mutate tol "$FAST/drude_g140.dat" "$W/rf/vrf_1000_1_140.dat" 3 1e-12; check run_acceptance "fast tol" fail rrun fast "$W/src.cu"
rsetup; rm "$W/rf/vrf_1000_4_100.dat"; check run_acceptance "fast missing" fail rrun fast "$W/src.cu"
rsetup; mutate empty "$FAST/drude_g100.dat" "$W/rf/vrf_1000_1_100.dat"; cp "$W/rf/vrf_1000_1_100.dat" "$W/ra/tests/fast_openspace/drude_g100.dat"
check run_acceptance "fast both:empty" fail rrun fast "$W/src.cu"
rsetup; rm -rf "$W/ra/tests/fast_openspace"; check run_acceptance "fast ref dir missing" fail rrun fast "$W/src.cu"
rsetup; check run_acceptance "full ident" pass rrun full "$W/src.cu"
rsetup; MK mutate nan "$GOLD/vacuum_r40_g140.dat" "$W/rf/vrf_30000_4_140.dat" 1; check run_acceptance "full nan" fail rrun full "$W/src.cu"
rsetup; check run_acceptance "pbc-plrc ident" pass rrun pbc-plrc "$W/src.cu"
rsetup; MK mutate rows "$ROOT/tests/golden_pbc_plrc/spectra.dat" "$W/rf/pbc_dx20.dat"; check run_acceptance "pbc-plrc rows" fail rrun pbc-plrc "$W/src.cu"
rsetup; check run_acceptance "pbc-tmm ident" pass rrun pbc-tmm "$W/src.cu"
rsetup; MK mutate tol "$T/good.dat" "$W/rf/femtowave_fp64_dx20.dat" 2 5e-3; check run_acceptance "pbc-tmm tol" fail rrun pbc-tmm "$W/src.cu"
rsetup; check run_acceptance "pbc w/o baseline" fail rrun pbc "$W/src.cu"
rsetup; check run_acceptance "unknown mode" fail rrun bogus "$W/src.cu"

python3 tests/host/test_example_spectral_grids.py || exit 1

echo "--------------------------------------------------------------"
echo " $nrow rows, $nwrong with the wrong verdict"
[ $nwrong -eq 0 ] && { echo "verifier negative tests passed"; exit 0; }
echo "verifier negative tests FAILED"; exit 1
