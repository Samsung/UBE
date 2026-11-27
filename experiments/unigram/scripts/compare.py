#!/usr/bin/env python3
# Copyright 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Compute UBE's change from UTF-8 from FLORES-200 measurements.

Each ``--setting LABEL DIRECTORY`` names one training setting and the
directory that holds, for its four tokenizers ``ube_unigram``,
``bytelevel_unigram``, ``ube_bpe`` and ``bytelevel_bpe``, the token counts
``<name>.json`` of ``paper/scripts/measure_flores.py`` and the boundary counts
``<name>.boundaries.json`` of ``measure_boundaries.py``. For both Unigram and
BPE, it computes the following quantities for UBE and UTF-8 (the 256 symbols
of ``ByteLevel``) and UBE's percentage change, ``100 * (UBE / UTF-8 - 1)``.

* the mean tokens per sentence of the 3-byte group: the languages in which at
  least half of the FLORES-200 characters (Unicode scalar values, spaces
  included) take 3 or more UTF-8 bytes, 39 of the 204, as the unweighted mean
  of their per-language means;
* the mean tokens per English (``eng_Latn``) sentence;
* the Gini coefficient of the 203 non-English token premiums, as defined in
  ``measure_flores.py``;
* the total tokens of all languages;
* the highest non-English token premium divided by the lowest, and the sample
  variance of the non-English premiums;
* the token boundaries that fall inside a character per 1,000 characters of
  the 3-byte group, from the sentences that ``measure_boundaries.py``
  measured in those languages.

For each base alphabet it also gives the total tokens of the Unigram
tokenizer relative to the BPE tokenizer, ``100 * (Unigram / BPE - 1)``.

It prints the two tables of the repository README and a table of the Unigram
tokenizers' total tokens relative to BPE, which the README quotes. The second
table has a row for each setting, with the Unigram tokenizers. With
``--output`` the script also writes the values of both models to a JSON file.
The measurements must come from the FLORES-200 file given with ``--flores``.
Training sample sizes recorded from trainer metadata must agree within a setting.

Usage::

    python scripts/compare.py --setting "1 GiB text, 16K" results/1gib_16000 \\
        --setting "1 GiB text, 32K" results/1gib_32000 --output results/comparison.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "paper" / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))

import measure_flores  # noqa: E402
from measure_boundaries import BASE_ALPHABETS, load_flores_with_sha256, same_file  # noqa: E402
from measure_boundaries import SUFFIX as BOUNDARIES_SUFFIX  # noqa: E402

MODELS = {"unigram": ("ube_unigram", "bytelevel_unigram"), "bpe": ("ube_bpe", "bytelevel_bpe")}
GROUP_RULE = "at least half of the characters (Unicode scalar values) take 3 or more UTF-8 bytes"
BOUNDARY_FIELDS = (
    "n",
    "characters",
    "total",
    "measured_sentences",
    "measured_characters",
    "measured_tokens",
    "token_boundaries",
    "within_character_boundaries",
    "special_token_sentences",
    "uncovered_sentences",
)
MINUS = "\u2212"
THREE_BYTE_CHAR = re.compile(r"[\u0800-\uffff]")


def three_byte_group(flores: dict[str, list[str]]) -> list[str]:
    """Languages in which at least half of the characters take 3 or more UTF-8 bytes."""
    group = []
    for lang, sentences in sorted(flores.items()):
        chars = long = 0
        for sentence in sentences:
            chars += len(sentence)
            long += sum(1 for ch in sentence if ord(ch) >= 0x800)
        if chars and 2 * long >= chars:
            group.append(lang)
    return group


def change(ube: float | None, bytelevel: float | None) -> float | None:
    return 100 * (ube / bytelevel - 1) if ube is not None and bytelevel else None


def load_report(path: Path, flores: dict[str, list[str]], flores_sha256: str) -> dict:
    if not path.is_file():
        raise SystemExit(f"{path} not found")
    try:
        report = json.loads(path.read_bytes())
    except ValueError as error:
        raise SystemExit(f"{path}: invalid measurement JSON ({error})") from None
    if not isinstance(report, dict) or report.get("tokenizer") != path.stem:
        raise SystemExit(f"{path}: expected a measurement of {path.stem}")
    if report.get("flores_sha256") != flores_sha256:
        raise SystemExit(f"{path}: measured on another FLORES-200 file than --flores")
    digest = report.get("tokenizer_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise SystemExit(f"{path}: invalid tokenizer_sha256")
    if type(report.get("vocab_size")) is not int or report["vocab_size"] <= 0:
        raise SystemExit(f"{path}: invalid vocab_size")
    results = report.get("results")
    if not isinstance(results, dict) or set(results) != set(flores):
        raise SystemExit(f"{path}: the languages differ from the FLORES-200 file")
    if "languages" in report and (type(report["languages"]) is not int or report["languages"] != len(results)):
        raise SystemExit(f"{path}: inconsistent language count")
    for lang, sentences in flores.items():
        row = results[lang]
        n = row.get("n") if isinstance(row, dict) else None
        if type(n) is not int or n <= 0 or n != len(sentences):
            raise SystemExit(f"{path}: invalid sentence count for {lang} (expected {len(sentences)}, got {n!r})")
        total, avg = row.get("total"), row.get("avg")
        if type(total) is not int or total < 0 or type(avg) not in (int, float) or avg != total / n:
            raise SystemExit(f"{path}: inconsistent token total or mean for {lang}")
    if not results[measure_flores.ENGLISH]["total"]:
        raise SystemExit(f"{path}: English has zero tokens, so token premiums are undefined")
    return report


def measured_cut_capacity(
    sentences: list[str], sorted_lengths: list[int], alphabet: str, measured: int, characters: int
) -> int | None:
    """Bound possible cuts inside measured characters. Return None if too few sentences fit either subset."""
    if not measured:
        return 0
    sentence_cuts = []
    for sentence in sentences:
        length = len(sentence)
        cuts = len(sentence.encode("utf-8")) - length
        if alphabet == "UniversalByteLevel":
            cuts -= len(THREE_BYTE_CHAR.findall(sentence))
        sentence_cuts.append((length, cuts))
    total = sum(cuts for _, cuts in sentence_cuts)
    skipped = len(sentences) - measured
    if not skipped:
        return total

    def possible_cuts(count: int, chars: int) -> list[int]:
        # A sentence in this subset must leave enough characters for its other count - 1 members.
        others = count - 1
        shortest = sum(sorted_lengths[:others])
        longest = sum(sorted_lengths[len(sorted_lengths) - others :])
        return sorted(cuts for length, cuts in sentence_cuts if shortest <= chars - length <= longest)

    included = possible_cuts(measured, characters)
    excluded = possible_cuts(skipped, sum(sorted_lengths) - characters)
    if len(included) < measured or len(excluded) < skipped:
        return None
    # At most the largest measured capacities can contribute, and the skipped sentences must retain their cuts.
    return min(sum(included[-measured:]), total - sum(excluded[:skipped]))


def load_boundaries(path: Path, report: dict, flores: dict[str, list[str]], flores_sha256: str) -> dict:
    """Boundary counts of the tokenizer measured in ``report``, checked against its token counts."""
    kind = report["tokenizer"]
    if not path.is_file():
        raise SystemExit(f"{path} not found: run scripts/measure_boundaries.py on the tokenizer")
    try:
        boundaries = json.loads(path.read_bytes())
    except ValueError as error:
        raise SystemExit(f"{path}: invalid measurement JSON ({error})") from None
    if not isinstance(boundaries, dict) or boundaries.get("tokenizer") != kind:
        raise SystemExit(f"{path}: expected a boundary measurement of {kind}")
    if boundaries.get("flores_sha256") != flores_sha256:
        raise SystemExit(f"{path}: measured on another FLORES-200 file than --flores")
    if boundaries.get("tokenizer_sha256") != report["tokenizer_sha256"]:
        raise SystemExit(f"{path}: measured another tokenizer than {kind}.json")
    if boundaries.get("base_alphabet") != BASE_ALPHABETS[kind.split("_")[0]]:
        raise SystemExit(f"{path}: expected the {BASE_ALPHABETS[kind.split('_')[0]]} base alphabet for {kind}")
    results = boundaries.get("results")
    if not isinstance(results, dict) or set(results) != set(flores):
        raise SystemExit(f"{path}: the languages differ from the FLORES-200 file")
    if type(boundaries.get("languages")) is not int or boundaries["languages"] != len(results):
        raise SystemExit(f"{path}: inconsistent language count")
    if type(boundaries.get("vocab_size")) is not int or boundaries["vocab_size"] != report["vocab_size"]:
        raise SystemExit(f"{path}: vocabulary size differs from {kind}.json")
    if "corpus_text_bytes" in boundaries:
        size = boundaries["corpus_text_bytes"]
        if type(size) is not int or size <= 0:
            raise SystemExit(f"{path}: invalid corpus_text_bytes")
    for lang, sentences in flores.items():
        row = results[lang]
        if not isinstance(row, dict) or any(type(row.get(key)) is not int or row[key] < 0 for key in BOUNDARY_FIELDS):
            raise SystemExit(f"{path}: invalid boundary counts for {lang}")
        if row["n"] != len(sentences) or row["total"] != report["results"][lang]["total"]:
            raise SystemExit(f"{path}: the sentences or tokens of {lang} differ from {kind}.json")
        lengths = sorted(map(len, sentences))
        if row["characters"] != sum(lengths):
            raise SystemExit(f"{path}: the characters of {lang} differ from the FLORES-200 file")
        if row["uncovered_sentences"]:
            count = row["uncovered_sentences"]
            raise SystemExit(f"{path}: the tokens of {count} {lang} sentences do not cover their base symbols")
        measured, skipped = row["measured_sentences"], row["special_token_sentences"]
        chars, tokens = row["measured_characters"], row["measured_tokens"]
        if measured + skipped != row["n"] or not sum(lengths[:measured]) <= chars <= sum(lengths[skipped:]):
            raise SystemExit(f"{path}: inconsistent measured sentence or character counts for {lang}")
        excluded_tokens = row["total"] - tokens
        if excluded_tokens < skipped or (skipped == 0 and excluded_tokens != 0):
            raise SystemExit(f"{path}: inconsistent measured token count for {lang}")

        # Each measured, nonempty sentence has one more token than internal token boundaries.
        nonempty = tokens - row["token_boundaries"]
        empty = lengths.count(0)
        if not max(0, measured - empty) <= nonempty <= min(measured, row["n"] - empty) or (
            not nonempty and (chars or tokens)
        ):
            raise SystemExit(f"{path}: inconsistent boundary counts for {lang}")
        # Between characters there are at most chars - nonempty cuts. Inside characters,
        # each base symbol after a character's first symbol provides one possible cut.
        inside = row["within_character_boundaries"]
        capacity = measured_cut_capacity(sentences, lengths, boundaries["base_alphabet"], measured, chars)
        if capacity is None:
            raise SystemExit(f"{path}: inconsistent measured sentence or character counts for {lang}")
        if inside > min(capacity, 3 * chars) or not 0 <= row["token_boundaries"] - inside <= chars - nonempty:
            raise SystemExit(f"{path}: inconsistent boundary counts for {lang}")
    return boundaries


def model_values(
    ube: dict, bytelevel: dict, ube_boundaries: dict, bytelevel_boundaries: dict, group: list[str]
) -> dict:
    """UBE, UTF-8 bytes (ByteLevel) and the change for one model."""

    def quantities(report: dict, boundaries: dict) -> dict[str, float | None]:
        results = report["results"]
        english = results[measure_flores.ENGLISH]["avg"]
        premiums = [results[lang]["avg"] / english for lang in sorted(results) if lang != measure_flores.ENGLISH]
        lowest, highest = min(premiums), max(premiums)
        if lowest == highest:
            # Summing identical fractional premiums can leave a rounding error in either dispersion statistic.
            gini = 0.0
            variance = 0.0 if len(premiums) > 1 else None
        else:
            gini = measure_flores.gini(premiums)
            variance = float(np.var(premiums, ddof=1))
        characters = sum(boundaries[lang]["measured_characters"] for lang in group)
        within = sum(boundaries[lang]["within_character_boundaries"] for lang in group)
        return {
            "group_mean_tokens": math.fsum(results[lang]["avg"] for lang in group) / len(group),
            "english_mean_tokens": english,
            "gini": gini,
            "total_tokens": sum(result["total"] for result in results.values()),
            "max_over_min_premium": highest / lowest if lowest > 0 else None,
            "premium_variance": variance,
            "group_within_character_boundaries_per_1000": 1000 * within / characters if characters else None,
        }

    u, b = quantities(ube, ube_boundaries), quantities(bytelevel, bytelevel_boundaries)
    return {key: {"ube": u[key], "bytelevel": b[key], "change_pct": change(u[key], b[key])} for key in u}


def compare_setting(label: str, directory: Path, flores, flores_sha256: str, group: list[str]) -> dict:
    reports = {
        kind: load_report(directory / f"{kind}.json", flores, flores_sha256)
        for kinds in MODELS.values()
        for kind in kinds
    }
    sizes = {report["vocab_size"] for report in reports.values()}
    if len(sizes) != 1:
        raise SystemExit(f"{directory}: the four tokenizers have different vocabulary sizes {sorted(sizes)}")
    if len({report["tokenizer_sha256"] for report in reports.values()}) != len(reports):
        raise SystemExit(f"{directory}: multiple tokenizer kinds have the same tokenizer SHA-256")
    boundaries = {
        kind: load_boundaries(directory / f"{kind}{BOUNDARIES_SUFFIX}", report, flores, flores_sha256)
        for kind, report in reports.items()
    }
    training_sizes = {report["corpus_text_bytes"] for report in boundaries.values() if "corpus_text_bytes" in report}
    if len(training_sizes) > 1:
        raise SystemExit(f"{directory}: different training sample sizes in bytes {sorted(training_sizes)}")
    setting = {"label": label, "directory": str(directory), "vocab_size": sizes.pop()}
    for model, (ube_kind, bytelevel_kind) in MODELS.items():
        setting[model] = model_values(
            reports[ube_kind],
            reports[bytelevel_kind],
            boundaries[ube_kind]["results"],
            boundaries[bytelevel_kind]["results"],
            group,
        )
        setting[model]["tokenizer_sha256"] = {
            ube_kind: reports[ube_kind]["tokenizer_sha256"],
            bytelevel_kind: reports[bytelevel_kind]["tokenizer_sha256"],
        }
    setting["unigram_vs_bpe"] = {}
    for base in BASE_ALPHABETS:
        unigram, bpe = setting["unigram"]["total_tokens"][base], setting["bpe"]["total_tokens"][base]
        setting["unigram_vs_bpe"][base] = {
            "unigram_total_tokens": unigram,
            "bpe_total_tokens": bpe,
            "change_pct": change(unigram, bpe),
        }
    return setting


def percent(value: float | None) -> str:
    """A change with one decimal, as in the README: -15.1% is written with a minus sign."""
    return "N/A" if value is None else f"{value:+.1f}%".replace("-", MINUS)


def value_pair(ube: float | None, bytelevel: float | None) -> list[str]:
    """Two values with one decimal, the lower displayed value in bold (both when they are equal)."""
    cells = ["N/A" if value is None else f"{value:.1f}" for value in (ube, bytelevel)]
    if "N/A" not in cells:
        lowest = min(float(cell) for cell in cells)
        cells = [f"**{cell}**" if float(cell) == lowest else cell for cell in cells]
    return cells


def row_label(label: str) -> str:
    """A setting label as one Markdown cell."""
    return " ".join(label.splitlines()).replace("\\", "\\\\").replace("|", r"\|")


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """The first column left-aligned and the others right-aligned, padded to equal widths."""
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows)]

    def line(cells: list[str]) -> str:
        padded = [cells[0].ljust(widths[0])] + [cell.rjust(width) for cell, width in zip(cells[1:], widths[1:])]
        return "| " + " | ".join(padded) + " |"

    rule = [":" + "-" * (widths[0] - 1)] + ["-" * (width - 1) + ":" for width in widths[1:]]
    return "\n".join([line(header), "| " + " | ".join(rule) + " |", *(line(row) for row in rows)])


def readme_table(settings: list[dict], group_size: int) -> str:
    group = "1 language" if group_size == 1 else f"{group_size} languages"
    header = [
        "UBE vs UTF-8 (FLORES-200 devtest)",
        f"Unigram: {group}",
        f"BPE: {group}",
        "Unigram: English",
        "Unigram: Gini",
    ]
    rows = [
        [
            row_label(setting["label"]),
            percent(setting["unigram"]["group_mean_tokens"]["change_pct"]),
            percent(setting["bpe"]["group_mean_tokens"]["change_pct"]),
            percent(setting["unigram"]["english_mean_tokens"]["change_pct"]),
            percent(setting["unigram"]["gini"]["change_pct"]),
        ]
        for setting in settings
    ]
    return markdown_table(header, rows)


def values_table(settings: list[dict]) -> str:
    """The second README table: UBE and UTF-8 values of the Unigram tokenizers, one row per setting."""
    header = [
        "UBE and UTF-8 (FLORES-200 devtest)",
        "Splits: UBE",
        "Splits: UTF-8",
        "Max/min: UBE",
        "Max/min: UTF-8",
        "Variance: UBE",
        "Variance: UTF-8",
    ]
    rows = []
    for setting in settings:
        row = [f"Unigram, {row_label(setting['label'])}"]
        for quantity in ("group_within_character_boundaries_per_1000", "max_over_min_premium", "premium_variance"):
            values = setting["unigram"][quantity]
            row += value_pair(values["ube"], values["bytelevel"])
        rows.append(row)
    return markdown_table(header, rows)


def unigram_vs_bpe_table(settings: list[dict]) -> str:
    """The Unigram tokenizers' total tokens relative to the BPE tokenizers with the same base alphabet."""
    header = ["Unigram vs BPE (FLORES-200 devtest)", "UBE", "UTF-8"]
    rows = [
        [
            row_label(setting["label"]),
            percent(setting["unigram_vs_bpe"]["ube"]["change_pct"]),
            percent(setting["unigram_vs_bpe"]["bytelevel"]["change_pct"]),
        ]
        for setting in settings
    ]
    return markdown_table(header, rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--setting",
        nargs=2,
        action="append",
        required=True,
        metavar=("LABEL", "DIRECTORY"),
        help="a table row label and the directory containing token counts and boundary counts for its four tokenizers",
    )
    parser.add_argument("--flores", type=Path, default=measure_flores.DEFAULT_FLORES)
    parser.add_argument("--output", type=Path, help="write every value to this JSON file")
    args = parser.parse_args()
    if args.output is not None:
        kinds = [kind for pair in MODELS.values() for kind in pair]
        inputs = [args.flores] + [
            Path(directory) / f"{kind}{suffix}"
            for _, directory in args.setting
            for kind in kinds
            for suffix in (".json", BOUNDARIES_SUFFIX)
        ]
        clashes = sorted({str(path) for path in inputs if same_file(args.output, path)})
        if clashes:
            parser.error(f"--output would overwrite input files: {', '.join(clashes)}")

    flores, flores_sha256 = load_flores_with_sha256(args.flores)
    if not flores.get(measure_flores.ENGLISH):
        raise SystemExit(f"{args.flores}: no {measure_flores.ENGLISH} sentences")
    if len(flores) == 1:
        raise SystemExit(f"{args.flores}: token premiums require a non-English language")
    group = three_byte_group(flores)
    if not group:
        raise SystemExit(f"{args.flores}: no language meets the 3-byte group rule")
    settings = [
        compare_setting(label, Path(directory), flores, flores_sha256, group) for label, directory in args.setting
    ]
    if args.output is not None:
        comparison = {
            "flores_sha256": flores_sha256,
            "languages": len(flores),
            "three_byte_group": {"rule": GROUP_RULE, "languages": group},
            "change": "100 * (UBE / UTF-8 - 1)",
            "unigram_vs_bpe_change": "100 * (Unigram / BPE - 1)",
            "settings": settings,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as directory:
            temporary = Path(directory) / "comparison.json"
            temporary.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(args.output)
    print(readme_table(settings, len(group)))
    print()
    print(values_table(settings))
    print()
    print(unigram_vs_bpe_table(settings))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OSError as error:
        raise SystemExit(str(error)) from None
