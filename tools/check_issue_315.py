#!/usr/bin/env python3
"""Reproduce the documentation and validator evidence for issue #315."""

import hashlib
import re
import subprocess
import sys


BASELINE = "248e042b445e2727c5935c8a168ea75fa5d10d6a"
PREVIOUS_FIX = "7bf4bbb591e874dc87f5816654459d6fadbbdbd3"
PREVIOUS_BASELINE = "871d47ed1a915caddc09713b392db28cf8d6ecf1"
IDENTITY_SHA256 = "8503b67df75e3d5c9763e98b124b7f3f6d428d3e804f0ee175976fd4e70ed046"
REFERENCE = "docs/reference.md"
RUNNER = "tools/check_issue_315.py"
VALIDATOR = "tools/check_material_json.py"
SILVER = "materials/Ag_SCP_M3.json"
GOLD = "materials/Au_RP_M3.json"


def git(*args):
    return subprocess.check_output(["git", *args])


def gate(name, passed, detail):
    status = "OK" if passed else "FAIL"
    print(f"[{status}] {name} - {detail}", flush=True)
    return passed


def reference_parts(data):
    prefix, materials = data.decode("utf-8").split("## 6. Materials", 1)
    materials, suffix = materials.split("## 7.", 1)
    return prefix, materials, suffix


def identity_matches(commit):
    identities = git("show", "-s", "--format=%an <%ae>%n%cn <%ce>", commit).splitlines()
    return len(identities) == 2 and all(
        hashlib.sha256(identity).hexdigest() == IDENTITY_SHA256 for identity in identities
    )


def check_commit():
    reference = git("show", f"HEAD:{REFERENCE}")
    prefix, _, suffix = reference_parts(reference)
    base_prefix, _, base_suffix = reference_parts(git("show", f"{BASELINE}:{REFERENCE}"))
    commits = git("rev-list", f"{BASELINE}..HEAD").decode().splitlines()
    expected_changes = {f"M\t{REFERENCE}", f"A\t{RUNNER}"}
    passed = (
        git("show", "-s", "--format=%P", "HEAD").decode().split() == [PREVIOUS_FIX, BASELINE]
        and git("show", "-s", "--format=%P", PREVIOUS_FIX).decode().split() == [PREVIOUS_BASELINE]
        and commits == [git("rev-parse", "HEAD").decode().strip(), PREVIOUS_FIX]
        and all(identity_matches(commit) for commit in commits)
        and set(git("diff", "--name-status", BASELINE, "HEAD").decode().splitlines()) == expected_changes
        and prefix == base_prefix
        and suffix == base_suffix
        and b"\r" not in reference
        and not reference.startswith(b"\xef\xbb\xbf")
        and subprocess.run(["git", "diff", "--check", BASELINE, "HEAD"]).returncode == 0
    )
    print(f"Baseline: {BASELINE}")
    print(f"Delivered commit: {git('rev-parse', 'HEAD').decode().strip()}")
    return gate("commit scope and identity", passed,
                "reference section, evidence runner, merge parents and both commit identities checked")


def check_reference():
    _, section, _ = reference_parts(git("show", f"HEAD:{REFERENCE}"))
    section = " ".join(section.split())
    expectations = {
        "selected-band loss": (
            "e^{+iω t}", "positive Im(ε) means loss", "negative Im(ε) means gain",
            "zero means neither", "strictly positive", "0.5 nm", "300–900 nm", "--band LO HI",
        ),
        "model and Courant requirements": (
            "default command requires all three checks", "Re(a) ≤ 0", "γ must be ≥ 0",
            "default 0.5", "--courant S", "S <= 0.98 * sqrt(eps_inf / 3)",
            "three-dimensional centered-Q",
        ),
        "sampled scope": (
            "logarithmic scan samples 0.1–20 µm", "warning by default",
            "causes failure with `--strict`", "no continuous-band passivity proof",
            "[Materials](materials.md)",
        ),
    }
    results = [
        gate(name, all(marker in section for marker in markers), "committed reference wording")
        for name, markers in expectations.items()
    ]
    git("cat-file", "-e", "HEAD:docs/materials.md")
    return all(results)


def probe(name, fixture, flags, expected_exit, markers):
    command = [VALIDATOR, *flags, fixture]
    # Read the committed source and fixture so checkout edits cannot affect the evidence.
    for path in (VALIDATOR, fixture):
        if git("show", f"HEAD:{path}") != git("show", f"{BASELINE}:{path}"):
            return gate(name, False, f"{path} differs from the baseline")
    # The validator accepts a file argument. Require its runtime inputs to match the commit.
    for path in (VALIDATOR, fixture):
        with open(path, "rb") as stream:
            if stream.read() != git("show", f"HEAD:{path}"):
                return gate(name, False, f"{path} differs from the delivered commit")
    run = subprocess.run([sys.executable, "-B", *command], capture_output=True, text=True)
    print("python -B " + " ".join(command))
    for line in run.stdout.splitlines():
        if re.match(r"^  (\[1\]|\[3\] CFL| +requested Courant|\[5\]|==>)", line):
            print(line)
    if run.stderr:
        print(run.stderr, end="")
    passed = run.returncode == expected_exit and all(marker in run.stdout for marker in markers)
    return gate(name, passed, f"exit {run.returncode}; expected {expected_exit}")


def main():
    if sys.argv[1:] == ["--original-courant-probe"]:
        return 0 if probe("original Courant refusal probe", SILVER, ["--courant", "1"], 1,
                          ("requested Courant = 1.0000   **FAIL**",)) else 1
    if sys.argv[1:]:
        return 2

    results = [check_commit(), check_reference()]
    cases = (
        ("default wider-band warning", SILVER, [], 0, ("**WARNING**", "==> PASS")),
        ("strict wider-band failure", SILVER, ["--strict"], 1, ("**WARNING**", "==> **FAIL**")),
        ("selected-band failure", SILVER, ["--band", "1200", "1300"], 1,
         ("**FAIL** (<= 0", "==> **FAIL**")),
        ("Courant refusal", GOLD, ["--courant", "1"], 1,
         ("requested Courant = 1.0000   **FAIL**", "==> **FAIL**")),
    )
    results.extend(probe(*case) for case in cases)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
