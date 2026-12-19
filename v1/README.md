# Tokenizers 1.0 with Universal Byte-Level Encoding (UBE)

This folder is Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers)
v1.0.0-rc.2, the 1.0 release candidate, with the Universal Byte-Level Encoding
(UBE) from
[**Universal Byte-Level Encoding: UTF-8/UTF-16 Routing to Reduce Cross-Script
Token-Budget Disparities**](https://openreview.net/pdf?id=PYtjaNdYaM) (NeurIPS 2026).
The repository root holds UBE on `tokenizers` v0.23.3; see the
[repository README](../README.md).

UBE is a byte representation for byte-level BPE that keeps BPE training and
merges standard. The default alphabet has 384 symbols. ASCII uses 128 entries
of the GPT-2 byte map. Other characters use UTF-16LE bytes at U+E100 + byte.
The original 512-symbol alphabet also keeps two-byte UTF-8 characters in UTF-8.

## Installation

Use Python 3.10 or newer and a [Rust toolchain](https://rustup.rs) to build
from source, in a fresh virtual environment: the package keeps the name and
version of its upstream base (`tokenizers` 1.0.0rc2).

```bash
python -m venv .venv
source .venv/bin/activate
pip install "git+https://github.com/Samsung/UBE@main#subdirectory=v1/bindings/python"
```

## Usage

```python
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("tokenizer.json")
encoding = tokenizer.encode("Hi 빙고 🩷💚", add_special_tokens=False)
assert tokenizer.decode(encoding.ids) == "Hi 빙고 🩷💚"
```

A UBE `tokenizer.json` loads like any other: one trained with the example
below, or with `UniversalByteLevelBPETokenizer` and its default options in the
repository root.

## Training

The `train_universal_byte_level` example of `tk-train` trains a UBE tokenizer
and writes it as a `tokenizer.json`:

```bash
cd v1/tokenizers/tk-train
cargo run --release --example train_universal_byte_level -- \
    --vocab-size 32000 \
    --special-token "<s>" --special-token "<pad>" --special-token "</s>" \
    --special-token "<unk>" --special-token "<mask>" \
    --output tokenizer.json corpus.txt
```

Each line of the input files is one training sequence, including its line
ending, and `--min-frequency` defaults to 2. The example starts from the same
384-symbol alphabet as `UniversalByteLevelBPETokenizer.train` in the repository
root. Add `--alphabet-size 512` to train the original version. The saved file
records which encoding to use.

## What this folder adds

- A `universal_byte_level` field on the BPE model. `tk-serialize` writes the number
  `384` for the default encoding and the boolean `true` for the original one.
- `tk_encode::utils::universal_byte_level`, with the alphabet (`alphabet`) and
  the spelling of text in it (`spell`).
- Conversion of the root package's `UniversalByteLevel384` and `UniversalByteLevel`
  pre-tokenizer tags to the corresponding model field (`tk-convert`).
- UBE training with `tk-train`: the `train_universal_byte_level` example.

For the library's full API, see the upstream
[README](https://github.com/huggingface/tokenizers/blob/v1.0.0-rc.2/README.md).

## License

This folder is a modified version of Hugging Face `tokenizers` v1.0.0-rc.2. The
Hugging Face code keeps its Apache License 2.0; see `LICENSE`. The UBE
modifications and additions are Copyright 2026 Samsung Electronics Co., Ltd. and
are licensed under CC BY-NC-SA 4.0; see
[`LICENSE-CC-BY-NC-SA-4.0`](../LICENSE-CC-BY-NC-SA-4.0) and [`NOTICE`](../NOTICE). To
cite UBE, see the [repository README](../README.md#citation).
