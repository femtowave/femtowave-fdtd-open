"""Negative controls for the acceptance verifier; no solver/GPU evidence."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import manual_contract as contract


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.case = {"id": "A", "family": "refusal-reasons", "kind": "refusal",
                     "source": "src/scene_openspace.cu:10275",
                     "pattern": "FDTD_OPEN_TB: the three-slab path needs the double E update"}
        self.log = "FATAL: FDTD_OPEN_TB: the three-slab path needs the double E update\n"
        self.obs = {"id": "A", "rc": 1, "stdout": self.log,
                    "run": "synthetic-negative-control", "command": "synthetic",
                    "binary_sha256": "a" * 64, "evidence_kind": "synthetic"}
        self.plan = {"families": ["refusal-reasons"], "cases": [self.case]}

    def test_old_predicate_false_positive(self):
        log = "FATAL: scatterer lies outside flux box\n"
        self.assertTrue(1 != 0 and "FATAL" in log)  # Exact HUNT2 predicate.
        self.assertEqual(contract.judge(self.case, {"rc": 1, "stdout": log})[0], "FAIL")

    def test_first_fatal_must_be_intended(self):
        self.assertEqual(contract.judge(self.case, {"rc": 1,
            "stdout": "FATAL: earlier unrelated guard\n" + self.log})[0], "FAIL")
        self.assertEqual(contract.judge(self.case, self.obs)[0], "OK")

    def test_crash_success_timeout_missing(self):
        for rc in (0, -11):
            self.assertEqual(contract.judge(self.case, {"rc": rc, "stdout": self.log})[0], "FAIL")
        for obs in (None, {"rc": None}, {"rc": 1, "timeout": True},
                    {"rc": 1, "infrastructure_error": True}):
            self.assertEqual(contract.judge(self.case, obs)[0], "VOID")

    def test_behavior_and_fallback(self):
        case = {"kind": "behavior", "pattern": r"\[TB\] default:",
                "forbid": ["running step by step"]}
        for rc, log, expected in ((0, "[TB] default: active", "OK"),
                                  (0, "", "FAIL"),
                                  (1, "[TB] default:", "FAIL"),
                                  (0, "[TB] default:\nFATAL: later error", "FAIL"),
                                  (0, "[TB] default: running step by step", "FAIL")):
            self.assertEqual(contract.judge(case, {"rc": rc, "stdout": log})[0], expected)

    def test_no_runtime_inference_from_synthetic_or_static(self):
        self.assertEqual(contract.audit(self.plan, [self.obs], [])["verdict"], "VOID")
        for key in ("run", "command", "binary_sha256"):
            obs = self.obs | {"evidence_kind": "solver-runtime"}
            del obs[key]
            self.assertEqual(contract.audit(self.plan, [obs], [])["verdict"], "VOID")

    def test_missing_families_pending_cases_and_original_red(self):
        legacy = [{"id": "H215", "verdict": "FAIL"}, {"id": "H001", "verdict": "VOID"}]
        before = copy.deepcopy(legacy)
        plan = copy.deepcopy(self.plan)
        plan["families"].append("e64")
        obs = self.obs | {"evidence_kind": "solver-runtime"}
        result = contract.audit(plan, [obs], legacy)
        self.assertEqual(result["families"]["refusal-reasons"], "OK")
        self.assertEqual(result["families"]["e64"], "VOID")
        self.assertEqual(result["families"]["implicit-defaults"], "VOID")
        self.assertEqual(result["legacy_results"], before)
        self.assertEqual(legacy, before)
        plan["cases"].append({"id": "E", "family": "e64", "pending": "approval absent"})
        self.assertEqual(contract.audit(plan, [obs], legacy)["verdict"], "VOID")

    def test_reduced_plan_cannot_drop_required_families(self):
        obs = self.obs | {"evidence_kind": "solver-runtime"}
        result = contract.audit(self.plan, [obs], [])
        self.assertEqual(result["families"]["refusal-reasons"], "OK")
        self.assertEqual(result["verdict"], "VOID")
        for family in contract.REQUIRED_FAMILIES:
            self.assertIn(family, result["families"])

    def test_duplicate_unregistered_and_reused_ids_rejected(self):
        for observations, legacy in (([self.obs, self.obs], []),
                                     ([self.obs | {"id": "extra"}], []),
                                     ([], [{"id": "A", "verdict": "FAIL"}])):
            with self.assertRaises(ValueError):
                contract.audit(self.plan, observations, legacy)

    def test_empty_generic_patterns_and_duplicate_plan_rejected(self):
        for pattern in ("", ".*", "FATAL"):
            plan = copy.deepcopy(self.plan)
            plan["cases"][0]["pattern"] = pattern
            with self.assertRaises(ValueError):
                contract.validate(plan)
        plan = copy.deepcopy(self.plan)
        plan["cases"].append(self.case)
        with self.assertRaises(ValueError):
            contract.validate(plan)

    def test_runtime_state_mismatch_cannot_pass(self):
        obs = dict(self.obs, contract_error="live state differs")
        self.assertEqual(contract.judge(self.case, obs), ("FAIL", "live state differs"))
        case = dict(kind="behavior", pattern=r"\[contract\]", state={"pbc:--dx-nm": 40})
        for text, expected in (("[contract] pbc:--dx-nm=40", "OK"),
                               ("[contract] pbc:--dx-nm=41", "FAIL"),
                               ("[contract] another=40", "FAIL"),
                               ("[contract] pbc:--dx-nm=nan", "FAIL")):
            self.assertEqual(contract.judge(case, {"rc": 0, "stdout": text})[0], expected)

    def test_derived_default_counts_require_live_valid_state(self):
        case = dict(kind="behavior", pattern=r"\[contract\]", derived_pbc=True)
        text = "\n".join("[contract] pbc:" + key + "=" + str(value) for key, value in
                         {"tau": 1, "dt": 1, "nz-time": 1, "pm": 1,
                          "derived-nmax": 4000, "derived-nmin": 1800}.items())
        self.assertEqual(contract.judge(case, {"rc": 0, "stdout": text})[0], "OK")
        self.assertEqual(contract.judge(case, {"rc": 0, "stdout": text.replace("4000", "3999")})[0], "FAIL")
        self.assertEqual(contract.judge(case, {"rc": 0, "stdout": "[contract] absent=1"})[0], "FAIL")

    def test_required_checkpoint_file_and_default_schedule(self):
        case = dict(kind="behavior", pattern="contract", required_files={"checkpoint.dat": "step=5000"})
        obs = {"rc": 0, "stdout": "contract", "file_facts": {"checkpoint.dat":
               {"bytes": 10, "sha256": "a"*64, "header": "step=5000"}}}
        self.assertEqual(contract.judge(case, obs)[0], "OK")
        for facts in ({}, {"checkpoint.dat": {"bytes": 0, "sha256": "a"*64, "header": "step=5000"}},
                      {"checkpoint.dat": {"bytes": 10, "sha256": "a"*64, "header": "step=8"}}):
            self.assertEqual(contract.judge(case, dict(obs, file_facts=facts))[0], "FAIL")
        case = dict(kind="behavior", pattern="contract", active_default_check=True)
        text = "[contract] pbc:derived-nmin=1800\n[contract] pbc:--check-every=100\n"
        for step, expected in ((1800, "OK"), (1700, "FAIL"), (1801, "FAIL")):
            self.assertEqual(contract.judge(case, {"rc": 0, "stdout": text+f"[AUTOSTOP_CHECK] step={step}"})[0], expected)

    def test_cli_preserves_files_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            payloads = [self.plan, [self.obs], [{"id": "H215", "verdict": "FAIL"}]]
            paths = [root / name for name in ("plan.json", "obs.json", "old.json")]
            for path, value in zip(paths, payloads):
                path.write_text(json.dumps(value))
            before = [p.read_bytes() for p in paths]
            output = root / "audit.json"
            command = [sys.executable, str(Path(contract.__file__)),
                       *map(str, paths), str(output)]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            result = json.loads(output.read_text())
            self.assertEqual(result["legacy_results"], payloads[2])
            self.assertEqual(result["scope"], "interface behavior only; no numerical accuracy verdict")
            saved = output.read_bytes()
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
            self.assertEqual(output.read_bytes(), saved)
            self.assertEqual([p.read_bytes() for p in paths], before)


if __name__ == "__main__":
    unittest.main()
