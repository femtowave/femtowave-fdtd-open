#!/usr/bin/env python3
"""Check the limitations page against the numeric inventory in its provenance page."""

import argparse
from collections import Counter
from pathlib import Path
import re
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/limitations.md"
NOTES = ROOT / "docs/limitations_provenance.md"
GATE = "limitations-provenance"
INVENTORY = "## Numeric inventory"
HEADER = "| Section | Passage starts with | Numbers | Job or record |"
DIVIDER = "|---|---|---|---|"

GROUPS = {
    1: ("1-default-material", "incomplete provenance"),
    2: ("2-and-13-sphere-resonance-and-refinement", "0.599"),
    4: ("4-auxiliary-line-endpoint", "report-only"),
    6: ("6-ccpr-and-chunked-dft", "no valid verdict"),
    8: ("8-historical-timing", "report-only"),
    9: ("9-periodic-run-length", "0.63%"),
    10: ("10-legacy-auto-stop-calibration", "incomplete provenance"),
    13: ("13-archived-2-d-smoothing-study", "Job 366"),
    14: ("14-absorber-thickness", "job 473b"),
    18: ("18-graded-z-lattice", "report-only"),
}
PRESERVED = {
    6: ("10.3%", "20.5%", "1e-6", "1e-5"),
    8: ("byte identity",),
    9: ("byte identity", "2e-3"),
    14: ("byte identity", "job 473b", "job 477"),
}
# Recognize standalone numerals, including signs, separators and exponents.
# Identifiers such as fp64 and Ag_SCP_M3 are not numeric claims.
NUMERAL = re.compile(
    r"(?<![\w.])[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+−-]?\d+)?(?=x\b|[^\w]|$)(?![.,]\d)"
)
LINK = re.compile(r"\]\(([^()\s]+)\)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sections(document):
    pattern = r"(?ms)^## (\d+)\. (.*?)(?=^## \d+\. |\Z)"
    result = {}
    for match in re.finditer(pattern, document):
        section = int(match[1])
        require(section not in result, f"duplicate limitations section {section}")
        result[section] = match[2]
    return result


def numerals(text):
    # Freeze the printed values, including precision and explicit signs.
    return Counter(NUMERAL.findall(text))


def passages(section):
    # The title, each prose paragraph and each table row are separate passages.
    title, _, body = section.partition("\n")
    body = re.sub(r"(?m)^(\|.*)$", r"\n\1\n", body)
    for part in [title, *re.split(r"\n\s*\n", body)]:
        visible = LINK.sub("]", part).translate(str.maketrans("|", " ", "*\x60[]"))
        passage = " ".join(visible.split())
        if numerals(passage):
            yield passage


def inventory(evidence):
    _, found, table = evidence.partition(f"\n{INVENTORY}\n")
    require(found, "missing numeric inventory")
    _, found, body = table.partition(f"\n{HEADER}\n{DIVIDER}\n")
    require(found, "invalid numeric inventory header")
    rows = body.strip().splitlines()

    for number, line in enumerate(rows, 1):
        cells = [cell.strip() for cell in line.split("|")]
        require(
            len(cells) == 6 and not cells[0] and not cells[-1] and all(cells[1:-1]),
            f"inventory row {number}: expected four populated cells",
        )
        section, prefix, values, source = cells[1:-1]
        require(section.isdecimal() and int(section) in GROUPS, f"inventory row {number}: unknown section")
        values = values.split("; ")
        require(
            all(NUMERAL.fullmatch(value) for value in values),
            f"inventory row {number}: invalid number list",
        )
        records = re.findall(r"\[([^\]]+)\]\(#[^)]+\)", source)
        require(
            records and all(re.search(r"\d", record) for record in records),
            f"inventory row {number}: expected a linked job or record ID",
        )
        yield int(section), prefix, Counter(values)


def compare_inventory(page, evidence):
    text = {n: list(passages(page[n])) for n in GROUPS}
    seen = {n: set() for n in GROUPS}
    for section, prefix, values in inventory(evidence):
        matches = [passage for passage in text[section] if passage.startswith(prefix)]
        require(len(matches) == 1, f"section {section}: provenance passage {prefix!r} matched {len(matches)} times")
        passage = matches[0]
        require(passage not in seen[section], f"section {section}: duplicate provenance for {prefix!r}")
        seen[section].add(passage)
        actual = numerals(passage)
        missing = list((actual - values).elements())
        stale = list((values - actual).elements())
        require(not missing, f"section {section}: missing provenance for {missing} in {prefix!r}")
        require(not stale, f"section {section}: provenance numbers absent: {stale} in {prefix!r}")

    for section, claims in text.items():
        for passage in claims:
            require(passage in seen[section], f"section {section}: missing provenance for passage {passage!r}")

    return sum(len(claims) for claims in text.values())


def check_links(document, page_path, notes):
    for link in sorted(set(LINK.findall(document))):
        target, _, anchor = unquote(link).partition("#")
        if "://" in target:
            continue
        path = page_path.parent / target if target else page_path
        linked_notes = (anchor and not target) or target == NOTES.name
        if linked_notes:
            body = notes
        elif anchor:
            body = path.read_text(encoding="utf-8")
        else:
            require(path.is_file(), f"missing provenance link target {link!r}")
            continue
        headings = re.findall(r"(?m)^#+ (.+)$", body)
        slugs = {re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-") for heading in headings}
        require(anchor in slugs, f"missing provenance link anchor {link!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=PAGE)
    parser.add_argument("--provenance", type=Path, default=NOTES)
    args = parser.parse_args()

    try:
        page = sections(args.page.read_text(encoding="utf-8"))
        evidence = args.provenance.read_text(encoding="utf-8")
        for section, (anchor, claim) in GROUPS.items():
            require(section in page, f"missing limitations section {section}")
            require(f"limitations_provenance.md#{anchor})" in page[section],
                    f"section {section}: missing provenance link")
            require(claim in page[section], f"section {section}: missing {claim!r}")
        for section, markers in PRESERVED.items():
            for marker in markers:
                require(marker in page[section], f"section {section}: missing {marker!r}")
        count = compare_inventory(page, evidence)
        page_links = "\n".join(
            f"]({link})"
            for section in GROUPS
            for link in LINK.findall(page[section])
            if link.startswith(("limitations_provenance.md#", "../"))
        )
        check_links(page_links, PAGE, evidence)
        check_links(evidence, NOTES, evidence)
    except (ValueError, OSError) as error:
        print(f"[FAIL] {GATE} {error}")
        return 1

    print(f"[OK] {GATE} {len(GROUPS)} sections, {count} numeric passages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
