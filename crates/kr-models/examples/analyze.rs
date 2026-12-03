use std::io::{self, BufRead, BufWriter, Write};

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut tokens = Vec::new();
    for line in stdin.lock().lines() {
        let line = line?;
        kr_models::analyzer::analyze_str(&line, &mut tokens);
        for (i, tok) in tokens.iter().enumerate() {
            if i > 0 {
                out.write_all(b" ")?;
            }
            out.write_all(tok.as_bytes())?;
        }
        out.write_all(b"\n")?;
    }
    out.flush()
}
