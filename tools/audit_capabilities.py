#!/usr/bin/env python3
"""Audit the capability catalog against its historical sources and release baseline."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import re
import subprocess


BASELINE = "248e042b445e2727c5935c8a168ea75fa5d10d6a"
MARKDOWN = "docs/capabilities.md"
CATALOG = "docs/capabilities.json"
REPOSITORY = "https://github.com/femtowave/femtowave-fdtd-open"
LIVE_NOTE = " Links labeled current figure provenance and issue links track the live sources."
LIVE_LINKS = {
    (
        "Issue #152",
        f"{REPOSITORY}/issues/152",
    ): ("docs/index.html", f'href="{REPOSITORY}/issues/152"'),
    (
        "Current figure provenance",
        f"{REPOSITORY}/blob/main/docs/assets/FIGURES_PROVENANCE.md#archived-inputs",
    ): ("docs/assets/FIGURES_PROVENANCE.md", "### Archived inputs"),
}
LINK = re.compile(r"(, )?\[([^\[\]\n]+)\]\(([^()\s]+)\)")
TARGET = re.compile(r"([\w.-]+(?:/[\w.-]+)*)(?::([1-9][0-9]*))?")
GATE = "capability-catalog"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, check=False)
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(detail or f"repository object lookup failed: {args[-1]}")
    return result.stdout


@lru_cache(maxsize=None)
def blob(revision, path):
    return git("cat-file", "blob", f"{revision}:{path}")


@lru_cache(maxsize=None)
def lines(revision, path):
    # Count source lines as displayed in a blob, without a phantom line after the final newline.
    return blob(revision, path).splitlines()


def catalog_refs(node):
    if isinstance(node, dict):
        yield from node.get("refs", [])
        for value in node.values():
            yield from catalog_refs(value)
    elif isinstance(node, list):
        for item in node:
            yield from catalog_refs(item)


def audit(candidate):
    markdown = blob(candidate, MARKDOWN).decode("utf-8")
    raw_catalog = blob(candidate, CATALOG)
    catalog = json.loads(raw_catalog)
    audited = catalog["audited_main_sha"]
    require(re.fullmatch(r"[0-9a-f]{40}", audited), "catalog requires a full audited commit hash")
    git("cat-file", "commit", audited)
    header = re.search(r"(?m)^Audited main commit \x60([0-9a-f]{40})\x60\.", markdown)
    require(header and header[1] == audited, "audited commit differs between the catalogs")

    anchors = set(re.findall(r'<a id="([^"]+)"></a>', markdown))
    counts = Counter()
    line_refs = Counter()
    files = Counter()

    def unpin(match):
        separator, label, url = match.groups()
        if url.startswith("#"):
            require(url[1:] in anchors, f"missing catalog anchor {url}")
            counts["anchors"] += 1
            return match[0]
        if label == "Machine-readable catalog, schema version 1" and url == "capabilities.json":
            return match[0]
        if (label, url) in LIVE_LINKS:
            require(separator, f"missing evidence separator before {label}")
            path, marker = LIVE_LINKS[label, url]
            require(marker.encode() in blob(BASELINE, path), f"missing live-source record for {label}")
            counts["live"] += 1
            return ""

        location = f"{MARKDOWN}:{markdown.count(chr(10), 0, match.start()) + 1}"
        target = TARGET.fullmatch(label)
        require(target, f"{location}: invalid evidence label {label!r}")
        path, number = target.groups()
        fragment = f"#L{number}" if number else ""
        expected = f"{REPOSITORY}/blob/{audited}/{path}{fragment}"
        require(url == expected, f"{location}: {label} must link to its audited revision, path and line")
        if number:
            line = int(number)
            require(line <= len(lines(audited, path)), f"{location}: {label} is outside the audited file")
            line_refs[label] += 1
        else:
            blob(audited, path)
            files[path] += 1
        return (separator or "") + f"[{label}](../{path}{fragment})"

    # Undo only the approved link edits, then compare the entire page to protect its prose and claims.
    restored = LINK.sub(unpin, markdown).replace(LIVE_NOTE, "", 1)
    require(LIVE_NOTE in markdown, "missing live-source note")
    require(restored.encode() == blob(BASELINE, MARKDOWN), "catalog Markdown differs beyond the citation edits")
    require(raw_catalog == blob(BASELINE, CATALOG), "machine-readable catalog differs from the release baseline")

    json_refs = Counter(catalog_refs(catalog))
    require(json_refs.keys() == line_refs.keys(), "Markdown and machine-readable line target sets differ")
    guides = Counter(scene[key] for scene in catalog["scenes"] for key in ("guide", "example"))
    require(guides == files, "Markdown and machine-readable guide and example citations differ")
    material_paths = {material["path"] for material in catalog["materials"]}
    cited_paths = {ref.rsplit(":", 1)[0] for ref in json_refs}
    require(material_paths <= cited_paths, "missing material file citations")

    drifted = []
    for ref in sorted(line_refs):
        path, number = ref.rsplit(":", 1)
        index = int(number) - 1
        baseline_lines = lines(BASELINE, path)
        if index >= len(baseline_lines) or baseline_lines[index] != lines(audited, path)[index]:
            drifted.append(ref)

    print(f"Audited revision {audited}")
    markdown_occurrences = sum(line_refs.values())
    file_occurrences = sum(files.values())
    print(f"[OK] {GATE} pinned evidence occurrences: {markdown_occurrences + file_occurrences}")
    print(f"[OK] {GATE} line targets: {len(line_refs)} distinct in both catalogs, "
          f"{markdown_occurrences} Markdown occurrences, {sum(json_refs.values())} data occurrences")
    print(f"[OK] {GATE} whole-file targets: {len(files)} distinct, {file_occurrences} occurrences, both catalogs")
    print(f"[OK] {GATE} material paths: {len(material_paths)} covered by audited line targets")
    print(f"[OK] {GATE} internal anchor links: {counts['anchors']}; locally recorded live links: {counts['live']}")
    print(f"Release baseline lines differing from audited lines: {len(drifted)} of {len(line_refs)} distinct targets")
    print(f"[OK] {GATE} release-baseline Markdown reproduced after undoing link edits; catalog data byte-identical")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", nargs="?", default="HEAD", help="candidate commit (default: HEAD)")
    args = parser.parse_args()
    try:
        candidate = git("rev-parse", "--verify", "--end-of-options", f"{args.candidate}^{{commit}}").decode().strip()
        print(f"Checking {candidate} against the release baseline {BASELINE}", flush=True)
        audit(candidate)
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"[FAIL] {GATE} {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
