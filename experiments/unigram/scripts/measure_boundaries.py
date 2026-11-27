#!/usr/bin/env python3
# Copyright 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Count the FLORES-200 token boundaries that fall inside a character.

Each ``tokenizer.json`` must have no normalizer and the UBE
(``UniversalByteLevel``) or the ``ByteLevel`` pre-tokenizer without a prefix
space. Every nonblank devtest sentence is encoded, and the boundaries between
consecutive tokens are placed among the base symbols of the sentence, each
token covering as many base symbols as its text has characters. A character
takes as many base symbols as it has UTF-8 bytes, except that with UBE a
character of 3 UTF-8 bytes takes 2. A token boundary falls inside a character
when it lies between two base symbols of the same character.

For each language, the output gives sentence, character and token counts for
all sentences and for the measured subset. For that subset it also reports
the number of boundaries between consecutive tokens and how many fall inside
a character. It counts exclusions separately for sentences with a special
or unknown token and for remaining sentences whose token lengths do not add
up to their base-symbol count. The script prints the sentence coverage of
each report. In its second table, ``compare.py`` pools the Unigram counts
across the 3-byte group.

Usage::

    python scripts/measure_boundaries.py tokenizers/1gib_32000/*/tokenizer.json \\
        --output-dir results/1gib_32000

The output file of a tokenizer takes the tokenizer directory's name, for
example ``ube_unigram.boundaries.json``, next to the token counts that
``paper/scripts/measure_flores.py`` writes as ``ube_unigram.json``.
If the training metadata from ``train_tokenizer.py`` is present, the report
also records the training sample's size in text bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "paper" / "scripts"))

import measure_flores  # noqa: E402

BASE_ALPHABETS = {"ube": "UniversalByteLevel", "bytelevel": "ByteLevel"}
SUFFIX = ".boundaries.json"


def same_file(first: Path, second: Path) -> bool:
    """Whether two paths name the same file, through symbolic or hard links."""
    if first.resolve() == second.resolve():
        return True
    try:
        return first.exists() and second.exists() and first.samefile(second)
    except OSError:
        return False


def base_alphabet(config: dict) -> str:
    """The pre-tokenizer type of a tokenizer whose base symbols can be placed in the text."""
    if config.get("normalizer") is not None:
        raise ValueError("the tokenizer has a normalizer")
    pre_tokenizer = config.get("pre_tokenizer")
    kind = pre_tokenizer.get("type") if isinstance(pre_tokenizer, dict) else None
    if kind not in BASE_ALPHABETS.values():
        raise ValueError(f"expected a UniversalByteLevel or ByteLevel pre-tokenizer, found {kind!r}")
    if pre_tokenizer.get("add_prefix_space"):
        raise ValueError("the pre-tokenizer adds a prefix space")
    return kind


def symbol_count(character: str, alphabet: str) -> int:
    """Base symbols of one character: its UTF-8 bytes, or 2 for a 3-byte character with UBE."""
    size = len(character.encode("utf-8"))
    return 2 if alphabet == "UniversalByteLevel" and size == 3 else size


def reserved_ids(tokenizer) -> set[int]:
    """The ids of the special added tokens and of the model's unknown token."""
    ids = {index for index, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    model = json.loads(tokenizer.to_str())["model"]
    if type(model.get("unk_id")) is int:
        ids.add(model["unk_id"])
    if isinstance(model.get("unk_token"), str) and tokenizer.token_to_id(model["unk_token"]) is not None:
        ids.add(tokenizer.token_to_id(model["unk_token"]))
    return ids


def count_sentence(sentence: str, tokens: list[str], alphabet: str) -> tuple[int, int] | None:
    """Token boundaries and boundaries inside a character; None when the tokens do not cover the sentence."""
    position, ends = 0, set()
    for character in sentence:
        position += symbol_count(character, alphabet)
        ends.add(position)
    lengths = [len(token) for token in tokens]
    if sum(lengths) != position:
        return None
    boundaries = within = cut = 0
    for length in lengths[:-1]:
        cut += length
        boundaries += 1
        if cut not in ends:
            within += 1
    return boundaries, within


def training_sample_metadata(tokenizer_path: Path, tokenizer_sha256: str) -> dict[str, int]:
    """The sample size from the trainer's metadata for these tokenizer bytes, when available."""
    path = tokenizer_path.with_suffix(".meta.json")
    if not path.is_file():
        return {}
    try:
        metadata = json.loads(path.read_bytes())
    except ValueError as error:
        raise SystemExit(f"{path}: invalid trainer metadata ({error})") from None
    if not isinstance(metadata, dict) or "corpus_text_bytes" not in metadata:
        return {}
    if metadata.get("tokenizer_sha256") != tokenizer_sha256:
        raise SystemExit(f"{path}: trainer metadata does not match {tokenizer_path}")
    size = metadata["corpus_text_bytes"]
    if type(size) is not int or size <= 0:
        raise SystemExit(f"{path}: invalid corpus_text_bytes")
    return {"corpus_text_bytes": size}


def measure(tokenizer_path: Path, flores: dict[str, list[str]]) -> dict:
    from tokenizers import Tokenizer

    raw = tokenizer_path.read_bytes()
    tokenizer_sha256 = hashlib.sha256(raw).hexdigest()
    training = training_sample_metadata(tokenizer_path, tokenizer_sha256)
    try:
        alphabet = base_alphabet(json.loads(raw))
    except (ValueError, AttributeError) as error:
        raise SystemExit(f"{tokenizer_path}: {error}") from None
    try:
        tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    except Exception as error:
        raise SystemExit(f"{tokenizer_path}: invalid tokenizer ({error})") from None
    name = measure_flores.tokenizer_name(tokenizer_path)
    base, _, model = name.partition("_")
    if base in BASE_ALPHABETS and model in ("unigram", "bpe"):
        if alphabet != BASE_ALPHABETS[base] or type(tokenizer.model).__name__.lower() != model:
            raise SystemExit(
                f"{tokenizer_path}: {name} requires the {BASE_ALPHABETS[base]} pre-tokenizer and {model} model"
            )
    tokenizer.no_padding()
    tokenizer.no_truncation()
    reserved = reserved_ids(tokenizer)
    results = {}
    for lang, sentences in flores.items():
        row = dict.fromkeys(
            (
                "characters",
                "total",
                "measured_sentences",
                "measured_characters",
                "measured_tokens",
                "token_boundaries",
                "within_character_boundaries",
                "special_token_sentences",
                "uncovered_sentences",
            ),
            0,
        )
        for sentence, encoding in zip(sentences, tokenizer.encode_batch(sentences), strict=True):
            ids = encoding.ids
            row["characters"] += len(sentence)
            row["total"] += len(ids)
            if reserved.intersection(ids) or any(encoding.special_tokens_mask):
                row["special_token_sentences"] += 1
                continue
            counts = count_sentence(sentence, encoding.tokens, alphabet)
            if counts is None:
                row["uncovered_sentences"] += 1
                continue
            row["measured_sentences"] += 1
            row["measured_characters"] += len(sentence)
            row["measured_tokens"] += len(ids)
            row["token_boundaries"] += counts[0]
            row["within_character_boundaries"] += counts[1]
        results[lang] = {"n": len(sentences), **row}
    return {
        "tokenizer": name,
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": tokenizer.get_vocab_size(),
        "base_alphabet": alphabet,
        **training,
        "languages": len(results),
        "results": results,
    }


def load_flores_with_sha256(path: Path) -> tuple[dict[str, list[str]], str]:
    """Read the nonblank sentences used by measure_flores.py and hash the bytes they came from."""
    if not path.is_file():
        raise SystemExit(f"{path} not found: run paper/scripts/prepare_flores.py from the repository root")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected an object with sentence_ columns")
        flores = {}
        for column, sentences in sorted(data.items()):
            if column.startswith("sentence_"):
                if not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
                    raise ValueError(f"{column} must be an array of sentences")
                # JSON can contain an escaped, isolated surrogate, which is not a Unicode scalar value.
                for sentence in sentences:
                    sentence.encode("utf-8")
                flores[column.removeprefix("sentence_")] = [s for s in sentences if s.strip()]
        if not flores:
            raise ValueError("expected at least one sentence_ column")
    except ValueError as error:
        raise SystemExit(f"{path}: invalid FLORES-200 data ({error})") from None
    if measure_flores.file_sha256(path) != digest:
        raise SystemExit(f"{path}: the FLORES-200 file changed while it was being loaded")
    return flores, digest


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tokenizers", type=Path, nargs="+", help="tokenizer.json files")
    parser.add_argument("--flores", type=Path, default=measure_flores.DEFAULT_FLORES)
    parser.add_argument("--output-dir", type=Path, required=True, help=f"write one <name>{SUFFIX} per tokenizer")
    args = parser.parse_args()

    names = [measure_flores.tokenizer_name(path) for path in args.tokenizers]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        parser.error(f"tokenizers must have distinct names: {', '.join(duplicates)}")
    outputs = [args.output_dir / f"{name}{SUFFIX}" for name in names]
    inputs = [*args.tokenizers, args.flores]
    clashes = sorted({str(output) for output in outputs for path in inputs if same_file(output, path)})
    if clashes:
        parser.error(f"--output-dir would overwrite input files: {', '.join(clashes)}")

    flores, flores_sha256 = load_flores_with_sha256(args.flores)
    print(f"FLORES-200 devtest: {len(flores)} languages", flush=True)
    for path, output in zip(args.tokenizers, outputs):
        report = measure(path, flores) | {"flores_sha256": flores_sha256}
        write_json(output, report)
        rows = report["results"].values()
        measured = sum(row["measured_sentences"] for row in rows)
        total = sum(row["n"] for row in rows)
        print(f"Wrote {output} ({measured:,} of {total:,} sentences measured)", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OSError as error:
        raise SystemExit(str(error)) from None
