use std::fs;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;

use kr_models::WordPieceTokenizer;

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: wordpiece <vocab.txt>");
        std::process::exit(2);
    }
    let text = fs::read_to_string(PathBuf::from(&args[1]))?;
    let tok = WordPieceTokenizer::from_vocab_lines(&text);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut ids = Vec::new();
    for line in stdin.lock().lines() {
        let line = line?;
        tok.tokenize(&line, &mut ids);
        for (i, id) in ids.iter().enumerate() {
            if i > 0 {
                out.write_all(b" ")?;
            }
            write!(out, "{id}")?;
        }
        out.write_all(b"\n")?;
    }
    out.flush()
}
