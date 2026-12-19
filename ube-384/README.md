# UBE with 384 base symbols

![Original UBE uses 512 symbols. Updated UBE uses 384, freeing 128 slots for BPE merges or reducing the size of an unpadded embedding table by 128 rows. The updated UBE also used fewer English tokens than UTF-8 byte-level BPE on FLORES-200 devtest.](alphabet.png)

## Try it

[Install the Python package from `main`](../README.md#installation). This example uses only base symbols, so it also shows how an unseen character is encoded when no BPE merge applies.

```python
from tokenizers import UniversalByteLevelBPETokenizer

tokenizer = UniversalByteLevelBPETokenizer()
tokenizer.train_from_iterator(["x"], vocab_size=384, show_progress=False)
assert tokenizer.get_vocab_size() == 384
assert tokenizer.encode("é").tokens == ["\ue1e9", "\ue100"]
ids = tokenizer.encode("Hi 빙고").ids
assert len(ids) == 7
assert tokenizer.decode(ids) == "Hi 빙고"
```

For [subword training](../README.md#usage), use your own corpus and a larger target vocabulary. Save `tokenizer.json` to preserve the alphabet, merges and token IDs. The pre-tokenizer tag is `UniversalByteLevel384` for the default or `UniversalByteLevel` for the original 512-symbol encoding. To train the latter, pass `alphabet_size=512` to the constructor.

## How the encoding works

Universal Byte-Level Encoding (UBE) now needs just **128 ASCII symbols and 256 UTF-16 byte values**. ASCII characters each use one symbol. For every other Unicode scalar, the encoder writes each UTF-16 code unit as two bytes, low byte first. A supplementary character uses two units, with the high surrogate first. The ASCII and UTF-16 alphabets are separate, so identical byte values in the two alphabets have distinct symbol IDs.

Take `Hi 빙고`. The two Latin letters and the space use one symbol each. Each Korean syllable uses two. That gives **7 input positions** in both versions of UBE, compared with **9** in UTF-8.

| Text | UTF-8 bytes | Updated UBE byte values | Symbols |
|:---|:---|:---|---:|
| `A` | `41` | `41` | 1 |
| `é` | `C3 A9` | `E9 00` | 2 |
| `빙` | `EB B9 99` | `59 BE` | 2 |
| `🌏` | `F0 9F 8C 8F` | `3C D8 0F DF` | 4 |

**Compatibility.** The table shows hexadecimal byte values. For example, the original UBE encodes `é` as `C3 A9`, while the updated encoding uses `E9 00`. Keep existing vocabularies and checkpoints paired with the encoding used to train them. The BPE comparisons use separately trained tokenizers.

## Subword tokenizers gain 128 merge slots

A vocabulary of **16,000 entries** with five special tokens leaves 15,483 slots for learned merges in the original UBE. The updated UBE leaves **15,611**. The same 128-slot gain holds at 32K and 64K. The base alphabet alone can still represent every Unicode scalar.

We trained each byte-pair encoding (BPE) tokenizer on the same 101-language sample. On FLORES-200 devtest, the updated UBE used **fewer English tokens** than UTF-8 byte-level BPE (BBPE) at every vocabulary size we tested.

**Across all 204 language–script pairs** in FLORES-200 devtest, the updated UBE used **4.12%, 2.83% and 1.89% fewer tokens** than UTF-8 BBPE at 16K, 32K and 64K. It also used fewer tokens in total than the original UBE at each size.

| Size | UTF-8 BBPE | Original UBE | Updated UBE |
|---:|---:|---:|---:|
| 16K | 15,271,144 | 14,704,066 | **14,641,285** |
| 32K | 14,014,322 | 13,658,463 | **13,617,199** |
| 64K | 12,822,147 | 12,603,017 | **12,579,710** |

**Token counts are also more even across languages.** The updated UBE has the lowest Gini coefficient of the three encodings at each vocabulary size. Lower values mean less disparity.

| Size | UTF-8 BBPE | Original UBE | Updated UBE |
|---:|---:|---:|---:|
| 16K | 0.228 | 0.200 | **0.198** |
| 32K | 0.229 | 0.210 | **0.208** |
| 64K | 0.228 | 0.215 | **0.213** |

The update changes both the base alphabet and the byte pairs available to BPE. The comparison measures their combined effect.

## Byte-level models keep short inputs with smaller tables

**Smaller tables.** With the same special tokens and one row per symbol, the updated UBE saves 128 rows in the input embedding before padding. An untied output projection saves another 128 rows.

**Shorter inputs than UTF-8.** On FLORES-200 devtest, both versions of UBE used **10.2% fewer positions in total** than UTF-8. They shortened inputs in 202 of 204 language–script pairs and matched UTF-8 in the other two. The Gini coefficient fell from **0.208 to 0.150**. These counts measure positions before any subword merging or patching.

| Language | UTF-8 positions | Both UBE versions | Savings vs. UTF-8 |
|:---|---:|---:|---:|
| Chinese (Simplified) | 120,803 | 82,081 | 32.1% |
| Japanese | 167,109 | 112,027 | 33.0% |
| Korean | 157,799 | 111,887 | 29.1% |
| Hindi | 337,439 | 234,314 | 30.6% |
| Thai | 364,857 | 245,493 | 32.7% |
| **All 204 pairs** | **40,510,766** | **36,367,621** | **10.2%** |

## Check the numbers

Both comparisons use the 1,012 parallel sentences in each of the 204 language–script pairs in FLORES-200 devtest.

- **BPE counts** use the original text. We trained each tokenizer on the same 101-language mC4 sample, about 50 MiB per language, with GPT-2-style splitting before symbol mapping, a minimum pair frequency of two and deterministic tie breaking. Vocabulary sizes include five special tokens. We counted tokens without adding sentence markers. The training setup differs from the main BPE experiments in the UBE paper.
- **Byte-level counts** use text normalized to Unicode NFC. Each input symbol occupies one position. These counts are independent of model weights or hardware.
- **Savings** compare the sums over all 204 pairs. For the **Gini coefficient**, divide each non-English count by the English count under the same method, then compute the population Gini across the 203 ratios.

[View the counts by language](counts.csv) or run the [summary script](summarize.py) from this directory with Python 3.9 or later. It reads only the CSV and uses the standard library. The columns use `ube_512` for the original encoding and `ube_384` for the updated encoding.

```sh
python3 summarize.py
```
