// Copyright 2026 Samsung Electronics Co., Ltd.
// SPDX-License-Identifier: CC-BY-NC-SA-4.0

//! Train a universal byte-level (UBE) BPE tokenizer and write it as a `tokenizer.json`.
//!
//! Each GPT-2 split is spelled with 128 ASCII and 256 UTF-16LE symbols by default.
//! Use `--alphabet-size 512` for the original routing. The saved model records the choice.
//!
//! ```text
//! cargo run --release --example train_universal_byte_level -- \
//!     --vocab-size 32000 --special-token "<s>" --special-token "</s>" \
//!     --output tokenizer.json corpus.txt [more.txt ...]
//! ```
//!
//! Every line is one sequence, line ending included. Options: `--vocab-size` (default 30000),
//! `--min-frequency` (default 2), `--special-token` (repeatable, at least one character per value),
//! `--max-token-length`, and `--output` (default `tokenizer.json`).
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use tk_encode::models::bpe::{BpeConfig, PipelineBPE};
use tk_encode::pipeline::{
    PipelineModel, PipelineNormalizer, PipelinePostProcessor, PipelinePreTokenizer,
    PipelineTokenizer, PreTokenizer, PreTokenizerScratch,
};
use tk_encode::pre_tokenizers::split::{Split, SplitPattern};
use tk_encode::tokenizer::SplitDelimiterBehavior;
use tk_encode::utils::byte_level::GPT2_REGEX_STR;
use tk_encode::utils::universal_byte_level::Alphabet;
use tk_encode::vocab::bucket_added_vocabulary::{AddedToken, AddedVocabulary};
use tk_train::{BpeTrainer, Trainer};

const USAGE: &str = "usage: train_universal_byte_level [--alphabet-size 384|512] [--vocab-size N] [--min-frequency N] \
                     [--special-token TOKEN]... [--max-token-length N] [--output PATH] FILE...";

struct Args {
    files: Vec<PathBuf>,
    output: PathBuf,
    vocab_size: usize,
    alphabet: Alphabet,
    min_frequency: u64,
    special_tokens: Vec<String>,
    max_token_length: Option<usize>,
}

fn parse_args(mut argv: impl Iterator<Item = String>) -> Result<Args, String> {
    fn number<T: FromStr>(option: &str, value: Option<String>) -> Result<T, String> {
        let value = value.ok_or_else(|| format!("{option} needs a value"))?;
        value
            .parse()
            .map_err(|_| format!("{option}: `{value}` is not a number"))
    }

    let mut args = Args {
        files: Vec::new(),
        output: PathBuf::from("tokenizer.json"),
        vocab_size: 30000,
        alphabet: Alphabet::default(),
        min_frequency: 2,
        special_tokens: Vec::new(),
        max_token_length: None,
    };
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "--alphabet-size" => {
                args.alphabet = match argv.next().as_deref() {
                    Some("384") => Alphabet::Compact,
                    Some("512") => Alphabet::Original,
                    _ => return Err("--alphabet-size must be 384 or 512".into()),
                };
            }
            "--vocab-size" => args.vocab_size = number(&arg, argv.next())?,
            "--min-frequency" => args.min_frequency = number(&arg, argv.next())?,
            "--max-token-length" => args.max_token_length = Some(number(&arg, argv.next())?),
            "--special-token" => {
                let token = argv.next().ok_or("--special-token needs a value")?;
                if token.is_empty() {
                    return Err("--special-token needs at least one character".into());
                }
                args.special_tokens.push(token);
            }
            "--output" => args.output = argv.next().ok_or("--output needs a value")?.into(),
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            option if option.starts_with("--") => return Err(format!("unknown option {option}")),
            _ => args.files.push(arg.into()),
        }
    }
    if args.files.is_empty() {
        return Err("no input files".into());
    }
    Ok(args)
}

/// Every line of every file, in order and with its line ending. The first read error ends the
/// stream and is kept in `error`.
struct Lines {
    files: std::vec::IntoIter<PathBuf>,
    current: Option<(PathBuf, BufReader<File>)>,
    error: Arc<Mutex<Option<String>>>,
}

impl Lines {
    fn new(files: Vec<PathBuf>, error: Arc<Mutex<Option<String>>>) -> Self {
        Self {
            files: files.into_iter(),
            current: None,
            error,
        }
    }

    fn fail(&mut self, path: &std::path::Path, e: std::io::Error) -> Option<String> {
        *self.error.lock().unwrap() = Some(format!("{}: {e}", path.display()));
        self.files = Vec::new().into_iter();
        self.current = None;
        None
    }
}

impl Iterator for Lines {
    type Item = String;

    fn next(&mut self) -> Option<String> {
        loop {
            if self.current.is_none() {
                let path = self.files.next()?;
                match File::open(&path) {
                    Ok(file) => {
                        self.current = Some((path, BufReader::with_capacity(1 << 20, file)));
                    }
                    Err(e) => return self.fail(&path, e),
                }
            }
            let (path, reader) = self.current.as_mut().expect("a file is open");
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => self.current = None,
                Ok(_) => return Some(line),
                Err(e) => {
                    let path = path.clone();
                    return self.fail(&path, e);
                }
            }
        }
    }
}

fn main() {
    let args = parse_args(std::env::args().skip(1)).unwrap_or_else(|e| {
        eprintln!("{e}\n{USAGE}");
        std::process::exit(2);
    });
    if let Err(e) = train(args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn train(args: Args) -> tk_encode::Result<()> {
    // The GPT-2 split, as the reader builds it for a `Split` on that pattern.
    let split = Split::native(
        SplitPattern::Regex(GPT2_REGEX_STR.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )?
    .canonicalized_for_pipeline()?;
    let pre_tokenizer = PipelinePreTokenizer::Split(split);
    let process = |sequence: &str| -> tk_encode::Result<Vec<String>> {
        let mut spans = Vec::new();
        pre_tokenizer.pre_tokenize(sequence, &mut PreTokenizerScratch::default(), &mut spans)?;
        Ok(spans
            .iter()
            .map(|span| args.alphabet.spell(&sequence[span.range()]))
            .collect())
    };

    let special_tokens: Vec<AddedToken> = args
        .special_tokens
        .iter()
        .map(|token| AddedToken::from(token.as_str(), true))
        .collect();
    let mut trainer = BpeTrainer::builder()
        .vocab_size(args.vocab_size)
        .min_frequency(args.min_frequency)
        .special_tokens(special_tokens)
        .initial_alphabet(args.alphabet.symbols().collect::<HashSet<char>>())
        .max_token_length(args.max_token_length)
        .build();

    let error = Arc::new(Mutex::new(None));
    trainer.feed(Lines::new(args.files, Arc::clone(&error)), process)?;
    if let Some(e) = error.lock().unwrap().take() {
        return Err(e.into());
    }
    let (vocab, merges, special_tokens) = trainer.train_vocab()?;
    let merge_count = merges.len();

    let model = PipelineBPE::from_config(BpeConfig {
        vocab: vocab.clone(),
        merges,
        universal_byte_level: true,
        ube_alphabet: args.alphabet,
        ..BpeConfig::default()
    })?;
    let mut added_vocabulary = AddedVocabulary::new();
    added_vocabulary.add_special_tokens(
        special_tokens,
        vocab.len(),
        |token| vocab.get(token).copied(),
        None::<&PipelineNormalizer>,
    )?;
    let tokenizer = PipelineTokenizer::from_parts(
        added_vocabulary,
        Vec::new(),
        pre_tokenizer,
        PipelineModel::BPE(model),
        PipelinePostProcessor::default(),
        None,
        Default::default(),
        None,
        None,
    );
    std::fs::write(&args.output, tk_serialize::to_json(&tokenizer)?)?;
    println!(
        "{}: {} tokens, {merge_count} merges",
        args.output.display(),
        vocab.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alphabet_defaults_to_compact_and_rejects_unknown_sizes() {
        let parse = |args: &[&str]| parse_args(args.iter().map(|s| s.to_string()));
        assert_eq!(parse(&["data"]).unwrap().alphabet, Alphabet::Compact);
        for (size, expected) in [("384", Alphabet::Compact), ("512", Alphabet::Original)] {
            let args = parse(&["--alphabet-size", size, "data"]).unwrap();
            assert_eq!(args.alphabet, expected);
        }
        assert!(parse(&["--alphabet-size", "387", "data"]).is_err());
        assert!(parse(&["data", "--alphabet-size"]).is_err());
    }

    #[test]
    fn special_tokens_have_content() {
        let args = ["--special-token", "", "corpus.txt"].map(str::to_owned);
        assert_eq!(
            parse_args(args.into_iter()).err().unwrap(),
            "--special-token needs at least one character"
        );
    }

    #[test]
    fn lines_keep_endings_and_file_order() {
        let dir = tempfile::tempdir().unwrap();
        let contents: &[&[u8]] = &[b"", b"a\n\r\nb\r\nlast", b"", "다음\n".as_bytes(), b""];
        let files = contents
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                let path = dir.path().join(format!("{i}.txt"));
                std::fs::write(&path, bytes).unwrap();
                path
            })
            .collect();
        let error = Arc::new(Mutex::new(None));
        let lines: Vec<_> = Lines::new(files, Arc::clone(&error)).collect();
        assert_eq!(lines, ["a\n", "\r\n", "b\r\n", "last", "다음\n"]);
        assert!(error.lock().unwrap().is_none());
    }

    #[test]
    fn the_first_read_error_ends_the_stream() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("invalid.txt");
        std::fs::write(&path, b"valid\n\xff\nlater\n").unwrap();
        let error = Arc::new(Mutex::new(None));
        let mut lines = Lines::new(
            vec![path.clone(), dir.path().join("missing.txt")],
            Arc::clone(&error),
        );
        assert_eq!(lines.next().as_deref(), Some("valid\n"));
        assert_eq!(lines.next(), None);
        let first_error = error.lock().unwrap().clone().unwrap();
        assert!(first_error.starts_with(&format!("{}:", path.display())));
        assert_eq!(lines.next(), None);
        assert_eq!(error.lock().unwrap().as_ref(), Some(&first_error));
    }

    #[test]
    fn file_errors_preserve_the_output() {
        let dir = tempfile::tempdir().unwrap();
        let valid = dir.path().join("valid.txt");
        let invalid = dir.path().join("invalid.txt");
        let output = dir.path().join("tokenizer.json");
        std::fs::write(&valid, "Hi 빙고 🩷💚\n").unwrap();
        std::fs::write(&invalid, b"valid\n\xff\n").unwrap();
        for path in [dir.path().join("missing.txt"), invalid] {
            for previous in [None, Some("previous tokenizer")] {
                if let Some(text) = previous {
                    std::fs::write(&output, text).unwrap();
                } else if output.exists() {
                    std::fs::remove_file(&output).unwrap();
                }
                let error = train(Args {
                    files: vec![valid.clone(), path.clone()],
                    output: output.clone(),
                    vocab_size: 520,
                    alphabet: Alphabet::default(),
                    min_frequency: 1,
                    special_tokens: vec!["<s>".into()],
                    max_token_length: None,
                })
                .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .starts_with(&format!("{}:", path.display()))
                );
                assert_eq!(std::fs::read_to_string(&output).ok().as_deref(), previous);
            }
        }
    }
}
