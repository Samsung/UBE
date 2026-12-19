"""Summarize the FLORES-200 counts in the adjacent CSV with Python 3.9+."""

import csv
from pathlib import Path

SIZES = (16000, 32000, 64000)
CODES = ("utf8", "ube_512", "ube_384")
ENGLISH = "eng_Latn"


def read_counts(path):
    fields = ["configuration", *(f"{code}_symbols" for code in CODES)]
    fields += [f"{code}_bpe_{size}" for size in SIZES for code in CODES]
    counts = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError("Unexpected columns in the counts file")
        for row in reader:
            lang = row.pop("configuration")
            if not lang or lang in counts or None in row or None in row.values():
                raise ValueError(
                    f"Invalid or duplicate configuration on line {reader.line_num}"
                )
            values = {key: int(value) for key, value in row.items()}
            if min(values.values()) <= 0:
                raise ValueError(f"Expected positive counts for {lang}")
            counts[lang] = values
    if len(counts) != 204 or ENGLISH not in counts:
        raise ValueError("Expected 204 configurations including English")
    return counts


def gini(values):
    """Population Gini of positive values, with equal weight per configuration."""
    x = sorted(values)
    n = len(x)
    return sum((2 * i - n - 1) * v for i, v in enumerate(x, 1)) / (n * sum(x))


def summarize(counts, field):
    english = counts[ENGLISH][field]
    premiums = [r[field] / english for lang, r in counts.items() if lang != ENGLISH]
    return sum(r[field] for r in counts.values()), gini(premiums)


def saving(reference, observed):
    return 100 * (reference - observed) / reference


def main():
    counts = read_counts(Path(__file__).with_name("counts.csv"))
    print(
        "Measure             UTF-8       UBE 512       UBE 384    UBE 384 savings vs UTF-8"
    )
    for label, suffix, decimals in [("Symbols", "symbols", 1)] + [
        (f"BPE {size:,}", f"bpe_{size}", 2) for size in SIZES
    ]:
        results = [summarize(counts, f"{code}_{suffix}") for code in CODES]
        totals, ginis = zip(*results)
        saved = saving(totals[0], totals[2])
        print(
            f"{label:<12}"
            + "".join(f"{v:14,}" for v in totals)
            + f"{saved:15.{decimals}f}%"
        )
        print("Gini        " + "".join(f"{v:14.3f}" for v in ginis))
    print("\nConfiguration    UTF-8 symbols    UBE 384 pos.    Savings")
    for lang in ("zho_Hans", "jpn_Jpan", "kor_Hang", "hin_Deva", "tha_Thai"):
        ref, updated = (counts[lang][c + "_symbols"] for c in ("utf8", "ube_384"))
        print(f"{lang:<16}{ref:14,}{updated:15,}{saving(ref, updated):10.1f}%")
    shorter = sum(r["ube_384_symbols"] < r["utf8_symbols"] for r in counts.values())
    ties = sum(r["ube_384_symbols"] == r["utf8_symbols"] for r in counts.values())
    print(f"\nUBE 384 vs UTF-8 symbol counts across {len(counts)} configurations")
    print(f"{shorter} shorter, {ties} tied, {len(counts) - shorter - ties} longer")


if __name__ == "__main__":
    main()
