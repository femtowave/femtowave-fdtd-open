#!/usr/bin/env python3
"""Host CCPR schema validation and exact serialization and permittivity checks."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from femtowave import Structure, StructureError, dispersion

OMEGA = 2 * np.pi * 299792458.0 / (np.geomspace(100.0, 20000.0, 61) * 1e-9)


def inline_json(*args, **kwargs):
    s = Structure()
    if s.material_pole_residue("film", *args, **kwargs) != "film":
        raise AssertionError("builder must return the structure material name")
    return s.to_json()


def tidy_pairs(model):
    pairs = [(complex(*p["a"]), complex(*p["c"])) for p in model["poles"]]
    if model["convention"] == "project":
        pairs = [(a.conjugate(), c.conjugate()) for a, c in pairs]
    return pairs


def pole_object(eps_inf, pairs):
    a, c = zip(*pairs)
    return SimpleNamespace(eps_inf=eps_inf, a=np.array(a), c=np.array(c))


class PoleResidueTests(unittest.TestCase):
    def test_material_files(self):
        tested = 0
        for path in sorted((ROOT / "materials").glob("*.json")):
            model = json.loads(path.read_text(encoding="utf-8"))
            if model["model"] != "pole_residue":
                continue
            with self.subTest(material=path.name):
                conv = model["convention"]
                ei = model["eps_inf"]
                supplied = [(p["a"], p["c"]) for p in model["poles"]]
                obj = pole_object(ei, tidy_pairs(model))
                routes = [
                    ((model,), {}),
                    ((obj,), {"convention": conv}),
                    ((ei, supplied), {"convention": conv}),
                    ((ei, [(complex(*a), complex(*c)) for a, c in supplied]), {"convention": conv}),
                ]

                tested += 1
                expected_json = inline_json(model)
                self.assertEqual(
                    json.loads(expected_json)["materials"],
                    {"film": {"pole_residue": {key: model[key] for key in ("convention", "eps_inf", "poles")}}},
                )
                expected_eps = dispersion.eps(model, OMEGA).tobytes()
                for args, kw in routes[1:]:
                    self.assertEqual(inline_json(*args, **kw), expected_json)
                    self.assertEqual(dispersion.eps(args[0], OMEGA, *args[1:], **kw).tobytes(), expected_eps)

                converted = deepcopy(model)
                converted["convention"] = "project" if conv == "tidy3d" else "tidy3d"
                for p in converted["poles"]:
                    p["a"][1] = -p["a"][1]
                    p["c"][1] = -p["c"][1]
                self.assertEqual(dispersion.eps(converted, OMEGA).tobytes(), expected_eps)
                converted_pairs = [(p["a"], p["c"]) for p in converted["poles"]]
                converted_kw = {"convention": converted["convention"]}
                converted_json = inline_json(converted)
                self.assertEqual(inline_json(obj, **converted_kw), converted_json)
                self.assertEqual(inline_json(ei, converted_pairs, **converted_kw), converted_json)
                self.assertEqual(dispersion.eps(obj, OMEGA, **converted_kw).tobytes(), expected_eps)
                self.assertEqual(dispersion.eps(ei, OMEGA, converted_pairs, **converted_kw).tobytes(), expected_eps)
        self.assertGreater(tested, 0)
        print(f"  {tested} shipped pole-residue materials match across all routes and conventions")

    def setUp(self):
        self.model = {"name": "source", "model": "pole_residue", "convention": "tidy3d",
                      "eps_inf": 1.5, "poles": [{"a": [-2.0, 3.0], "c": [4.0, -5.0]}]}

    def assert_rejected(self, model, *args, message, **kw):
        with self.assertRaisesRegex(ValueError, message):
            dispersion.eps(model, OMEGA, *args, **kw)
        s = Structure()
        with self.assertRaisesRegex(StructureError, message):
            s.material_pole_residue("film", model, *args, **kw)
        self.assertEqual(s.materials, {})

    def test_required_keys(self):
        for key in self.model:
            with self.subTest(key=key):
                bad = dict(self.model)
                del bad[key]
                self.assert_rejected(bad, message=f"missing required key '{key}'")

    def test_invalid_top_level_fields(self):
        for key, value, message in [
            ("unexpected", 0, "unexpected key"),
            ("name", 4, "name:"),
            ("name", "", "name:"),
            ("model", "lorentz", "model:"),
            ("model", "drude", "model:"),
            ("convention", "unknown", "convention:"),
            ("convention", [], "convention:"),
            ("eps_inf", 1 + 0j, "eps_inf:"),
            ("eps_inf", True, "eps_inf:"),
            ("eps_inf", "1.5", "eps_inf:"),
            ("eps_inf", float("nan"), "eps_inf:"),
            ("eps_inf", 10 ** 400, "eps_inf:"),
            ("note", 5, "note:"),
            ("fit", [], "fit:"),
            ("poles", {}, "poles:"),
            ("poles", [], "poles: expected 1 to 8"),
            ("poles", self.model["poles"] * 9, "poles: expected 1 to 8"),
        ]:
            with self.subTest(key=key, message=message):
                self.assert_rejected({**self.model, key: value}, message=message)

    def test_invalid_pole_fields(self):
        pole = self.model["poles"][0]
        for bad, message in [
            ([], "keys 'a' and 'c'"),
            ({"a": pole["a"]}, "keys 'a' and 'c'"),
            ({"c": pole["c"]}, "keys 'a' and 'c'"),
            ({**pole, "extra": 1}, "keys 'a' and 'c'"),
            ({**pole, "a": [-2.0]}, "poles.*a:"),
            ({**pole, "a": (-2.0, 3.0)}, "poles.*a:"),
            ({**pole, "a": [1.0, 3.0]}, r"poles\[0\]\.a: Re\(a\) must be <= 0"),
            ({**pole, "a": [-2.0, float("inf")]}, "poles.*a.*finite"),
            ({**pole, "c": [float("nan"), -5.0]}, "poles.*c.*finite"),
            ({**pole, "c": [4.0, float("-inf")]}, "poles.*c.*finite"),
            ({**pole, "c": [True, -5.0]}, "poles.*c.*finite"),
            ({**pole, "c": [4.0, "-5"]}, "poles.*c.*finite"),
        ]:
            with self.subTest(pole=bad):
                self.assert_rejected({**self.model, "poles": [bad]}, message=message)

    def test_invalid_other_routes(self):
        self.assert_rejected(1.5, [(-2.0,)], message="expected an .* pair")
        positive_pairs = [(1 + 3j, 1j)]
        message = r"poles\[0\]\.a: Re\(a\) must be <= 0"
        self.assert_rejected(1.5, positive_pairs, message=message)
        self.assert_rejected(pole_object(1.5, positive_pairs), message=message)
        self.assert_rejected(1.5, [(-2 + 1j, complex(float("inf"), 0))], message="finite")
        self.assert_rejected(1.5, [(-2 + 1j, 1j)], convention="unknown", message="convention:")
        self.assert_rejected(self.model, [(-2 + 1j, 1j)], message="supplied separately")
        self.assert_rejected(SimpleNamespace(eps_inf=1.5, a=[-2j], c=[]), message="equal length")
        self.assert_rejected(SimpleNamespace(eps_inf=1.5, a=-2j, c=1j), message="expected arrays")
        self.assert_rejected(SimpleNamespace(eps_inf=1.5, a=[[-2, 1]], c=[1j]), message="complex number")

    def test_zero_real_part_is_allowed(self):
        for a in (0j, 1e15j):
            with self.subTest(a=a):
                c = 1e14 + 2e14j
                model = {
                    **self.model,
                    "poles": [{"a": [a.real, a.imag], "c": [c.real, c.imag]}],
                }
                ei = model["eps_inf"]
                pairs = [(a, c)]
                expected_json = inline_json(model)
                stored = json.loads(expected_json)["materials"]["film"]["pole_residue"]
                self.assertEqual(stored["poles"], model["poles"])
                expected_eps = dispersion.eps(model, OMEGA)
                self.assertTrue(np.isfinite(expected_eps).all())
                for args in ((pole_object(ei, pairs),), (ei, pairs)):
                    self.assertEqual(inline_json(*args), expected_json)
                    self.assertEqual(
                        dispersion.eps(args[0], OMEGA, *args[1:]).tobytes(),
                        expected_eps.tobytes(),
                    )

    def test_optional_metadata_and_max_count(self):
        annotated = {
            **self.model,
            "note": "an optional description",
            "fit": {"a": "eps_inf", "eps_inf": "a", "method": ["a", "eps_inf"]},
        }
        self.assertEqual(inline_json(annotated), inline_json(self.model))
        self.assertEqual(dispersion.eps(annotated, OMEGA).tobytes(),
                         dispersion.eps(self.model, OMEGA).tobytes())
        full = {**annotated, "poles": annotated["poles"] * 8}
        self.assertEqual(len(json.loads(inline_json(full))["materials"]["film"]["pole_residue"]["poles"]), 8)
        self.assertTrue(np.isfinite(dispersion.eps(full, OMEGA[0])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
