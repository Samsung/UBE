# Copyright 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""The Unigram experiment runs within the repository and is documented and licensed with it."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1]
REPOSITORY = EXPERIMENT.parents[1]
sys.path.insert(0, str(EXPERIMENT / "scripts"))
sys.path.insert(0, str(REPOSITORY / "paper" / "scripts"))

import compare  # noqa: E402
import measure_flores  # noqa: E402
import sample_corpus  # noqa: E402

SCRIPTS = ("sample_corpus.py", "train_tokenizer.py", "measure_boundaries.py", "compare.py")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def markdown_table(path: Path, header: str) -> list[str]:
    """The lines of the table whose header row starts with ``header``."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index(next(line for line in lines if line.startswith(f"| {header}")))
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return lines[start:end]


def readme_unigram_table() -> list[str]:
    return markdown_table(REPOSITORY / "README.md", "UBE vs UTF-8 (FLORES-200 devtest)")


def table_cells(table: list[str]) -> list[list[str]]:
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in table[2:]]


def number(cell: str) -> float:
    return float(cell.strip("*").replace(compare.MINUS, "-").rstrip("%"))


def readme_unigram_section() -> str:
    text = (REPOSITORY / "README.md").read_text(encoding="utf-8")
    start = text.index("### Unigram tokenizers")
    return " ".join(text[start : text.index("\n## ", start)].split())


class LayoutTest(unittest.TestCase):
    def test_default_paths(self) -> None:
        self.assertEqual(sample_corpus.DEFAULT_SHARES, EXPERIMENT / "mixture_shares.json")
        self.assertTrue(sample_corpus.DEFAULT_SHARES.is_file())
        self.assertEqual(measure_flores.DEFAULT_FLORES, REPOSITORY / "paper" / "data" / "flores200_devtest.json")

    def test_command_help_from_experiment_and_repository_roots(self) -> None:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        for script in SCRIPTS:
            for cwd in (EXPERIMENT, REPOSITORY):
                with self.subTest(script=script, cwd=cwd.name):
                    result = subprocess.run(
                        [sys.executable, str((EXPERIMENT / "scripts" / script).relative_to(cwd)), "--help"],
                        cwd=cwd,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage:", result.stdout.lower())

    def test_files_carry_the_license_header(self) -> None:
        files = [EXPERIMENT / "README.md", EXPERIMENT / ".gitignore"]
        files += sorted((EXPERIMENT / "scripts").glob("*.py")) + sorted((EXPERIMENT / "tests").glob("*.py"))
        for path in files:
            with self.subTest(path=str(path.relative_to(REPOSITORY))):
                text = path.read_text(encoding="utf-8")
                self.assertIn("Copyright 2026 Samsung Electronics Co., Ltd.", text)
                self.assertIn("SPDX-License-Identifier: CC-BY-NC-SA-4.0", text)

    def test_notice_lists_the_experiments(self) -> None:
        notice = (REPOSITORY / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("  experiments/ (all files)\n", notice)

    def test_documentation_links_resolve(self) -> None:
        for path in (EXPERIMENT / "README.md", REPOSITORY / "README.md"):
            text = path.read_text(encoding="utf-8")
            for target in LINK.findall(text):
                if target.startswith(("http://", "https://", "#")):
                    continue
                with self.subTest(path=str(path.relative_to(REPOSITORY)), target=target):
                    self.assertTrue((path.parent / target.split("#")[0]).exists())
        readme = (REPOSITORY / "README.md").read_text(encoding="utf-8")
        self.assertIn("(experiments/unigram/README.md)", readme)
        experiment = (EXPERIMENT / "README.md").read_text(encoding="utf-8")
        owners = set(re.findall(r"github\.com/([A-Za-z0-9_.-]+)/UBE(?![\w-])", experiment))
        self.assertEqual(owners, {"Samsung"})

    def test_readme_table_is_the_comparison_layout(self) -> None:
        # Rendering the README's own values reproduces the README table exactly.
        table = readme_unigram_table()
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table[2:]]
        self.assertEqual(len(rows), 4)

        def value(cell: str) -> float:
            return float(cell.replace(compare.MINUS, "-").rstrip("%"))

        settings = [
            {
                "label": row[0],
                "unigram": {
                    "group_mean_tokens": {"change_pct": value(row[1])},
                    "english_mean_tokens": {"change_pct": value(row[3])},
                    "gini": {"change_pct": value(row[4])},
                },
                "bpe": {"group_mean_tokens": {"change_pct": value(row[2])}},
            }
            for row in rows
        ]
        self.assertEqual(compare.readme_table(settings, 39).splitlines(), table)
        self.assertIn("\n".join(table) + "\n", (EXPERIMENT / "README.md").read_text(encoding="utf-8"))

    def test_readme_values_table_is_the_comparison_layout(self) -> None:
        # Rendering the README's own values reproduces the second README table exactly, bold included.
        table = markdown_table(REPOSITORY / "README.md", "UBE and UTF-8 (FLORES-200 devtest)")
        rows = table_cells(table)
        self.assertEqual(len(rows), 4)
        quantities = ("group_within_character_boundaries_per_1000", "max_over_min_premium", "premium_variance")
        settings = []
        for row in rows:
            name, label = row[0].split(", ", 1)
            self.assertEqual(name, "Unigram")
            values = {
                quantity: {"ube": number(row[1 + 2 * i]), "bytelevel": number(row[2 + 2 * i])}
                for i, quantity in enumerate(quantities)
            }
            settings.append({"label": label, "unigram": values})
        self.assertEqual([s["label"] for s in settings], [row[0] for row in table_cells(readme_unigram_table())])
        self.assertEqual(compare.values_table(settings).splitlines(), table)
        self.assertIn("\n".join(table) + "\n", (EXPERIMENT / "README.md").read_text(encoding="utf-8"))

    def test_experiment_readme_unigram_vs_bpe_table_is_the_comparison_layout(self) -> None:
        table = markdown_table(EXPERIMENT / "README.md", "Unigram vs BPE (FLORES-200 devtest)")
        settings = [
            {
                "label": row[0],
                "unigram_vs_bpe": {"ube": {"change_pct": number(row[1])}, "bytelevel": {"change_pct": number(row[2])}},
            }
            for row in table_cells(table)
        ]
        self.assertEqual(
            [setting["label"] for setting in settings], [row[0] for row in table_cells(readme_unigram_table())]
        )
        self.assertEqual(compare.unigram_vs_bpe_table(settings).splitlines(), table)

    def test_readme_text_quotes_the_tables(self) -> None:
        # Every range in the README section is the range of the 1 GiB rows of a table that compare.py prints.
        section = readme_unigram_section()
        first = {row[0]: row for row in table_cells(readme_unigram_table())}
        values = {row[0]: row for row in table_cells(markdown_table(REPOSITORY / "README.md", "UBE and UTF-8"))}
        other = {row[0]: row for row in table_cells(markdown_table(EXPERIMENT / "README.md", "Unigram vs BPE"))}
        sizes = ("16K", "32K", "64K")
        one_gib = [f"1 GiB text, {size}" for size in sizes]

        def column(rows: dict, index: int, prefix: str = "") -> list[str]:
            return [rows[f"{prefix}{label}"][index] for label in one_gib]

        def value_range(cells: list[str], sign: int = 1) -> str:
            values = [sign * number(cell) for cell in cells]
            self.assertGreater(min(values), 0, f"wrong direction for {cells}")
            return f"{min(values):.1f}–{max(values):.1f}"

        def changes(index: int) -> str:
            return value_range(column(first, index), -1)

        def unigram_values(index: int) -> str:
            return value_range(column(values, index, "Unigram, "))

        def unigram_vs_bpe(index: int) -> str:
            return value_range(column(other, index))

        four_gib = [-number(first["4 GiB text, 32K"][i]) for i in (1, 3, 4)]
        self.assertGreater(min(four_gib), 0)
        expected = [
            f"UBE cuts mean tokens per sentence by {changes(1)}% with Unigram tokenizers, "
            f"compared with {changes(2)}% with BPE tokenizers",
            f"premiums falls by {changes(4)}%",
            f"English needs {changes(3)}% fewer tokens",
            f"needs {unigram_values(3)} times as many tokens per sentence as the least expensive, "
            f"compared with {unigram_values(4)} times with UTF-8",
            f"The variance of the premiums is {unigram_values(5)} with UBE and {unigram_values(6)} with UTF-8",
            f"place {unigram_values(1)} token boundaries inside a character per 1,000 "
            f"characters with UBE, compared with {unigram_values(2)} with UTF-8",
            f"Across the 204 languages combined, Unigram tokenizers need {unigram_vs_bpe(1)}% more tokens "
            "than BPE tokenizers trained on the same text when both "
            f"use UBE, compared with {unigram_vs_bpe(2)}% more when both use UTF-8",
            "reductions are {:.1f}% for the 39 languages, {:.1f}% for English and {:.1f}% for the Gini".format(
                *four_gib
            ),
        ]
        for phrase in expected:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, section)
        ranges = re.compile(r"\d+\.\d+–\d+\.\d+%?")
        self.assertCountEqual(ranges.findall(section), ranges.findall(" ".join(expected)))
        # The reductions for the 39 languages and for English grow from 16K to 32K to 64K.
        self.assertIn(
            "For both the 39-language mean and English, the percentage reductions grow from 16K to 32K to 64K", section
        )
        for index in (1, 3):
            reductions = [-number(cell) for cell in column(first, index)]
            self.assertEqual(reductions, sorted(set(reductions)))


if __name__ == "__main__":
    unittest.main()
