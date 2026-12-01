# gatelib.sh -- gate register. The summary prints only gates that were registered, never hand-typed text.
#
# Why: a summary that lists raw result lines and then prints "OK" by hand can claim a pass for a line
#       that is only a number (not a verdict), or even for a gate the job never ran.
#       Recording every verdict here and printing the summary from the record prevents that.
#
# Usage:
#   . /tmp/gatelib.sh
#   gate_ok   "Gate G1" "fast: four cases bit-identical"   # green
#   gate_bad  "D2-b′"   "1.004743 vs [1.005,1.015]"        # red
#   gate_void "Gate R"  "reference file not found"         # no valid verdict
#   gate_if   "Gate D0" "$rc" "three levels identical"     # rc==0 green, else red
#   gate_summary                                           # print summary + set exit code
#
# Rules (kept in sync with doc 07 R14):
#   1. The summary lists only registered gates. Unregistered ones cannot appear.
#   2. Every entry is exactly one of ok / bad / void; nothing else.
#   3. void is neither green nor red (see doc 07 R9).
#   4. gate_summary exit code: any bad => 1; void but no bad => 2; all green => 0.

# Per-job gate file: a shared fixed path would let two jobs sourcing gatelib.sh at the same time
#   truncate and interleave each other's gates. The default is a unique mktemp file; set _GATE_FILE to override.
if [ -z "${_GATE_FILE:-}" ]; then
  _GATE_FILE=$(mktemp "${TMPDIR:-/tmp}/_gates.XXXXXX.tsv") || { echo "gatelib: mktemp failed" >&2; return 2 2>/dev/null || exit 2; }
fi
: > "$_GATE_FILE"
export _GATE_FILE

_gate_put() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$_GATE_FILE"; }
gate_ok()   { _gate_put OK   "$1" "$2"; printf '  [OK]   %s%s\n'   "$1" "${2:+  — $2}"; }
gate_bad()  { _gate_put BAD  "$1" "$2"; printf '  [FAIL] %s%s\n'   "$1" "${2:+  — $2}"; }
gate_void() { _gate_put VOID "$1" "$2"; printf '  [VOID] %s%s   ← no valid verdict: neither green nor red\n' "$1" "${2:+  — $2}"; }
gate_if()   { if [ "$2" -eq 0 ] 2>/dev/null; then gate_ok "$1" "$3"; else gate_bad "$1" "$3 (rc=$2)"; fi; }

gate_summary() {
  local nok nbad nvoid
  # ⚠ Do not write `grep -c ... || echo 0`: with no match grep prints 0 AND returns 1,
  #    so `|| echo 0` adds a second 0 and the result has two lines. Count with awk instead.
  nok=$(awk -F'\t' '$1=="OK"{n++}   END{print n+0}' "$_GATE_FILE")
  nbad=$(awk -F'\t' '$1=="BAD"{n++}  END{print n+0}' "$_GATE_FILE")
  nvoid=$(awk -F'\t' '$1=="VOID"{n++} END{print n+0}' "$_GATE_FILE")
  echo
  echo "############ Summary (only gates this job actually ran and registered) ############"
  if [ ! -s "$_GATE_FILE" ]; then
    echo "  ⚠ No gates registered: this job made no verdict."
    echo "     Do not claim any result."
    return 2
  fi
  awk -F'\t' '{ tag = ($1=="OK") ? "[OK]  " : ($1=="BAD") ? "[FAIL]" : "[VOID]";
                printf "  %s %-34s %s\n", tag, $2, $3 }' "$_GATE_FILE"
  echo "  ----"
  printf "  green %d   red %d   no valid verdict %d\n" "$nok" "$nbad" "$nvoid"
  if [ "$nbad" -gt 0 ]; then
    echo "  => Red present. Do not claim all green; do not loosen thresholds after the fact."; return 1
  elif [ "$nvoid" -gt 0 ]; then
    echo "  => Some gates have no valid verdict. That is NOT green: rerun them in a new job (doc 07 R9)."; return 2
  else
    echo "  => All green."; return 0
  fi
}

# Exit-code propagation: if `gate_summary` is the last command of a pipeline (`| tee`) or of a subshell,
#   the job's exit code is that of tee/the subshell, not of the gates. Use gate_exit as the LAST line of a job:
#       gate_exit            # prints the summary and exits the job with 0 / 1 / 2
#   Do NOT pipe gate_exit (a pipeline runs it in a subshell, so its exit only leaves that subshell).
#   If the job output must be tee'd, tee the whole job from outside: `bash job.sh 2>&1 | tee log; exit ${PIPESTATUS[0]}`.
gate_exit() { gate_summary; local rc=$?; exit $rc; }
