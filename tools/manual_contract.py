#!/usr/bin/env python3
"""Judge manual-contract observations without promoting legacy/static evidence.

This is an offline verifier, not a solver or a GPU launcher. See
docs/manual_contract_coverage.md for the preregistration and evidence format.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys


REQUIRED_FAMILIES = (
    "e64-three-slab-controls", "multi-gpu-refusals", "implicit-defaults",
    "material-counts-and-shapes", "refusal-reasons", "active-pbc-controls",
)


def judge(case, observation):
    """Require the named first fatal, or positive evidence on successful exit."""
    if observation is None:
        return "VOID", "no runtime observation"
    if observation.get("timeout") or observation.get("infrastructure_error"):
        return "VOID", "run could not judge"
    if observation.get("contract_error"):
        return "FAIL", observation["contract_error"]
    rc = observation.get("rc")
    if type(rc) is not int:
        return "VOID", "no integer exit status"
    if rc < 0:
        return "FAIL", "process terminated by a signal"
    log = observation.get("stdout", "")
    fatal = re.findall(r"^\s*FATAL[^\n]*", log, re.MULTILINE)
    if case["kind"] == "refusal":
        if rc == 0:
            return "FAIL", "refusal returned success"
        if not fatal or not re.search(case["pattern"], fatal[0]):
            return "FAIL", "first FATAL does not identify the intended refusal"
    elif rc != 0 or fatal:
        return "FAIL", "successful behavior did not complete"
    elif not re.search(case["pattern"], log, re.MULTILINE):
        return "FAIL", "required runtime behavior is absent"
    for pattern in case.get("forbid", []):
        if re.search(pattern, log, re.MULTILINE):
            return "FAIL", "a forbidden fallback or diagnostic occurred"
    for name, pattern in case.get("required_files", {}).items():
        fact = observation.get("file_facts", {}).get(name, {})
        if (not re.fullmatch(r"[0-9a-f]{64}", fact.get("sha256", "")) or
                not isinstance(fact.get("bytes"), int) or fact["bytes"] <= 0 or
                not re.search(pattern, fact.get("header", ""))):
            return "FAIL", f"required runtime file is absent or has the wrong header: {name}"
    state = dict(re.findall(r"^\[contract\] ([^=]+)=(.*)$", log, re.MULTILINE))
    for key, expected in case.get("state", {}).items():
        actual = state.get(key)
        try:
            good = actual is not None and math.isclose(float(actual), float(expected),
                                                      rel_tol=1e-14, abs_tol=0)
        except (ValueError, TypeError):
            good = actual is not None and actual == expected
        if not good:
            return "FAIL", f"live state {key}: expected {expected}, observed {actual}"
    if case.get("derived_pbc"):
        try:
            tau = float(state["pbc:tau"])
            dt = float(state["pbc:dt"])
            nz = int(float(state["pbc:nz-time"]))
            pm = int(float(state["pbc:pm"]))
            cap = max(4000, int(12.0 * tau / dt) + 4 * nz + 2 * pm + 400)
            minimum = max(1800, int(8.0 * tau / dt) + 2 * nz + 2 * pm + 200)
            if (int(float(state["pbc:derived-nmax"])) != cap or
                    int(float(state["pbc:derived-nmin"])) != minimum):
                return "FAIL", "derived default step counts differ from the registered rules"
        except (KeyError, ValueError, ZeroDivisionError, OverflowError):
            return "FAIL", "derived default step-count state is absent or invalid"
    if case.get("active_default_check"):
        try:
            minimum = int(float(state["pbc:derived-nmin"]))
            interval = int(float(state["pbc:--check-every"]))
            steps = [int(s) for s in re.findall(r"^\[AUTOSTOP_CHECK\] step=(\d+)", log, re.MULTILINE)]
            if (interval <= 0 or not steps or steps[0] != ((minimum + interval - 1) // interval) * interval
                    or any(s % interval for s in steps)):
                return "FAIL", "default automatic-stop checks did not reach the registered schedule"
        except (KeyError, ValueError, OverflowError):
            return "FAIL", "automatic-stop scheduling state is absent or invalid"
    return "OK", "named runtime behavior observed"


def validate(plan):
    families = plan["families"]
    if not families or len(families) != len(set(families)):
        raise ValueError("families must be nonempty and unique")
    seen = set()
    for case in plan["cases"]:
        if case["id"] in seen:
            raise ValueError("duplicate case id")
        seen.add(case["id"])
        if case["family"] not in families:
            raise ValueError("case has an undeclared family")
        if case.get("pending"):
            continue
        if case["kind"] not in ("refusal", "behavior"):
            raise ValueError("kind must be refusal or behavior")
        if not case.get("pattern") or not case.get("source"):
            raise ValueError("a case needs a source and a nonempty diagnostic/behavior pattern")
        # Empty matches are as weak as the old generic FATAL test.
        if re.search(case["pattern"], ""):
            raise ValueError("pattern must not match empty text")
        if case["kind"] == "refusal" and re.search(case["pattern"], "FATAL: unrelated guard"):
            raise ValueError("a generic FATAL pattern is not a named refusal")
        for pattern in case.get("forbid", []):
            re.compile(pattern)


def audit(plan, observations, legacy):
    validate(plan)
    by_id = {}
    for observation in observations:
        ident = observation["id"]
        if ident in by_id:
            raise ValueError("duplicate observations cannot overwrite an earlier result")
        by_id[ident] = observation
    known = {c["id"] for c in plan["cases"]}
    if set(by_id) - known:
        raise ValueError("unregistered observation")
    old_ids = {c["id"] for c in legacy}
    if old_ids & known:
        raise ValueError("addendum ids must not replace original cases")
    rows = []
    for case in plan["cases"]:
        if case.get("pending"):
            verdict, reason = "VOID", case["pending"]
        else:
            observation = by_id.get(case["id"])
            verdict, reason = judge(case, observation)
            if observation is not None and verdict == "OK":
                # Synthetic host tests prove the checker only. Runtime acceptance
                # requires a traceable solver run and the actual binary identity.
                if not (observation.get("run") and observation.get("command")
                        and re.fullmatch(r"[0-9a-f]{64}", observation.get("binary_sha256", ""))
                        and observation.get("evidence_kind") == "solver-runtime"):
                    verdict, reason = "VOID", "missing solver runtime provenance"
        rows.append({"id": case["id"], "family": case["family"],
                     "verdict": verdict, "reason": reason})
    families = {}
    # A reduced plan cannot silently drop one of issue #194's obligations.
    for family in dict.fromkeys((*REQUIRED_FAMILIES, *plan["families"])):
        values = [r["verdict"] for r in rows if r["family"] == family]
        families[family] = ("FAIL" if "FAIL" in values else
                            "VOID" if not values or "VOID" in values else "OK")
    return {"legacy_results": legacy, "observations": observations,
            "addendum_results": rows, "families": families,
            "scope": "interface behavior only; no numerical accuracy verdict",
            "verdict": "FAIL" if "FAIL" in families.values() else
                       "VOID" if "VOID" in families.values() else "OK"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("observations", type=Path, help="JSON list; [] when not run")
    parser.add_argument("legacy_results", type=Path, help="unaltered HUNT2 results.json")
    parser.add_argument("output", type=Path, help="new file; refuses to overwrite")
    args = parser.parse_args()
    try:
        inputs = [p.read_bytes() for p in
                  (args.plan, args.observations, args.legacy_results)]
        result = audit(*(json.loads(data) for data in inputs))
        result["input_sha256"] = [hashlib.sha256(data).hexdigest() for data in inputs]
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError, re.error) as error:
        print(f"[VOID] manual contract: {type(error).__name__}", file=sys.stderr)
        return 2
    for family, verdict in result["families"].items():
        print(f"[{verdict}] {family}")
    return {"OK": 0, "FAIL": 1, "VOID": 2}[result["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
