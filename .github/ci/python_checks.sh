#!/usr/bin/env bash
# CI (no GPU): the Python package python/femtowave (structure builder, open-space runner, dispersion derivatives). The solver is replaced
# by a fake executable inside the test; the structure files the package writes are read back by the C++ reader
# (src/structure.hpp). Needs python3 + numpy.
#   1. tests/host/test_python_package.py (structures == example files, refusals, command line / environment, results)
#   2. tests/host/test_structure_load.py: Structure.load refuses what the C++ reader refuses, with the same message (#43)
#   3. reverse tests: a copy of the package with one rule broken must make the test exit 1.
set -eu
cd "$(dirname "$0")/../.."
B=ci_bin/python; mkdir -p $B
cat > $B/load.cc <<'CC'
#include "structure.hpp"
int main(int c, char** v) { int bad = 0; for (int i = 1; i < c; ++i) { fdtd::structure::Structure s; std::string e;
  if (!fdtd::structure::load(v[i], s, e)) { std::printf("  FAIL %s\n", e.c_str()); bad = 1; } else std::printf("  ok   %s: %zu objects, reach %.6g nm\n", v[i], s.objects.size(), s.reach_nm()); }
  return bad; }
CC
g++ -O2 -std=c++17 -I src $B/load.cc -o $B/load
cat > $B/reader.cc <<'CC'
#include "structure.hpp"
int main(int c, char** v) { if (c != 2) return 2; fdtd::structure::Structure s; std::string e;
  if (!fdtd::structure::load(v[1], s, e)) { std::printf("ERR %s\n", e.c_str()); return 1; }
  std::printf("OK\n"); fdtd::structure::print(s, stdout); return 0; }
CC
g++ -O2 -std=c++17 -I src $B/reader.cc -o $B/reader
echo "== tests/host/test_python_package.py"
python3 tests/host/test_python_package.py $B/load > $B/py.log || { cat $B/py.log; exit 1; }
tail -1 $B/py.log
echo "== tests/host/test_structure_load.py (Structure.load against the C++ reader)"
python3 tests/host/test_structure_load.py $B/reader > $B/load_py.log || { tail -30 $B/load_py.log; exit 1; }
tail -3 $B/load_py.log
echo "== tests/host/test_gds_to_structure.py (skips when gdstk is not installed)"
python3 tests/host/test_gds_to_structure.py $B/load > $B/gds.log || { cat $B/gds.log; exit 1; }
tail -1 $B/gds.log
echo "== tests/host/test_pole_residue.py (CCPR inputs, schema and exact equivalence)"
python3 tests/host/test_pole_residue.py > $B/pole_residue.log 2>&1 || { cat $B/pole_residue.log; exit 1; }
cat $B/pole_residue.log
echo "== tests/host/test_dispersion_grad.py (d eps / d p against complex-step, with teeth)"
python3 tests/host/test_dispersion_grad.py > $B/disp.log || { cat $B/disp.log; exit 1; }
tail -1 $B/disp.log
echo "== reverse tests: a broken rule must be caught"
bad=0
reverse() {   # reverse NAME FILE SED-EXPRESSION [TEST READER]
    local name=$1 file=$2 expr=$3 test=${4:-test_python_package.py} tool=${5:-$B/load}; local D=$B/rev_$name; rm -rf $D; mkdir -p $D/python $D/tests/host
    cp -r python/femtowave $D/python/; cp tests/host/$test $D/tests/host/
    ln -s "$PWD/examples" $D/examples; ln -s "$PWD/materials" $D/materials
    sed -e "$expr" python/femtowave/$file > $D/python/femtowave/$file
    cmp -s $D/python/femtowave/$file python/femtowave/$file && { echo "  FAIL $name: the sed expression changed nothing"; bad=1; return; }
    set +e; python3 $D/tests/host/$test $tool > $D/t.log 2>&1; local r=$?; set -e
    if [ $r = 1 ]; then echo "  ok   $name: $(grep -c '^  FAIL' $D/t.log) checks fail"
    else echo "  FAIL $name did not bite (rc $r)"; tail -5 $D/t.log; bad=1; fi
}
reverse box_reach_full_size structure.py 's/h = \[0.5 \* v for v in self.params\["size"\]\]/h = [v for v in self.params["size"]]/'
reverse no_path_rewrite structure.py 's/spec\["file"\] = os.path.relpath(os.path.abspath(spec\["file"\]), base)/pass/'
reverse radius_not_passed openspace.py 's/str(int(self.nfreq)), repr(r)\]/str(int(self.nfreq))]/'
reverse load_unknown_keys_accepted structure.py 's/            if k not in allowed:/            if False:/' test_structure_load.py $B/reader
reverse load_bool_as_number structure.py 's/    if isinstance(v, bool): return "boolean"/    if isinstance(v, bool): return "number"/' test_structure_load.py $B/reader
reverse load_any_version structure.py 's/    if v.text != "1":/    if v != 1:/' test_structure_load.py $B/reader
reverse load_no_file_check structure.py 's/            if not (os.path.exists(full) and os.access(full, os.R_OK)):/            if False:/' test_structure_load.py $B/reader
reverse load_duplicate_keys_accepted structure.py 's/        if k in seen:/        if False:/' test_structure_load.py $B/reader
reverse load_repeated_vertex_accepted structure.py 's/                if vs\[a\]\[0\] == vs\[b\]\[0\] and vs\[a\]\[1\] == vs\[b\]\[1\]:/                if False:/' test_structure_load.py $B/reader
[ $bad = 0 ] || { echo "python checks FAILED"; exit 1; }
echo "python checks passed"
