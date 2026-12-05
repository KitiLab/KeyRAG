//! Minimal command line parsing.
//!
//! The CLI carries no third-party dependencies, so the argument handling
//! lives here. The parser is deliberately small and explicit: a subcommand,
//! positional arguments, and long options that either carry a value or are
//! one of the known boolean flags.

use std::collections::BTreeMap;

/// Options that never take a value.
const BOOL_FLAGS: &[&str] = &["json", "help", "version", "restricted", "verify"];

/// A parsed command line.
#[derive(Debug, Default)]
pub struct Args {
    /// The subcommand name.
    pub command: String,
    /// Positional arguments, in order.
    pub positionals: Vec<String>,
    /// Long options and their optional values.
    pub flags: BTreeMap<String, Option<String>>,
}

impl Args {
    /// Parses an argument vector that does not contain the program name.
    pub fn parse(argv: &[String]) -> Result<Self, String> {
        let mut args = Args::default();
        let mut iter = argv.iter().peekable();
        if let Some(first) = iter.next() {
            if first.starts_with('-') {
                return Err(format!("expected a subcommand, found {first}"));
            }
            args.command = first.clone();
        }
        while let Some(token) = iter.next() {
            if let Some(rest) = token.strip_prefix("--") {
                let (name, inline) = match rest.split_once('=') {
                    Some((n, v)) => (n.to_string(), Some(v.to_string())),
                    None => (rest.to_string(), None),
                };
                if name.is_empty() {
                    return Err("empty option name".to_string());
                }
                let value = match inline {
                    Some(v) => Some(v),
                    None => {
                        if BOOL_FLAGS.contains(&name.as_str()) {
                            None
                        } else {
                            match iter.peek() {
                                Some(next) if !next.starts_with("--") => {
                                    iter.next().map(|v| v.to_string())
                                }
                                _ => None,
                            }
                        }
                    }
                };
                args.flags.insert(name, value);
            } else if token.starts_with('-') && token.len() > 1 {
                return Err(format!("unknown option {token}"));
            } else {
                args.positionals.push(token.clone());
            }
        }
        Ok(args)
    }

    /// Returns the value of an option.
    pub fn value(&self, name: &str) -> Option<&str> {
        self.flags.get(name).and_then(|v| v.as_deref())
    }

    /// Returns true when an option was given.
    pub fn has(&self, name: &str) -> bool {
        self.flags.contains_key(name)
    }

    /// Returns the value of an option, or fails with a usage error.
    pub fn require(&self, name: &str) -> Result<&str, String> {
        self.value(name)
            .ok_or_else(|| format!("missing required option --{name}"))
    }

    /// Returns the positional argument at the given index.
    pub fn positional(&self, index: usize) -> Option<&str> {
        self.positionals.get(index).map(String::as_str)
    }
}
