# KeyRAG Text Analyzer Specification

## Overview
KeyRAG uses a zero-dependency Unicode-aware text analyzer matching `tantivy` `en_stem` so lexical BM25 scores and term dictionaries align with the Phase 0 baseline.

## Pipeline
Given input UTF-8 text:
1. **Tokenize (`SimpleTokenizer`)**: split into maximal contiguous runs of `char::is_alphanumeric()` (Unicode alphanumeric). Non-alphanumeric characters are delimiters and are discarded.
2. **Length filter (`RemoveLongFilter(40)`)**: drop any token whose UTF-8 byte length is `>= 40` bytes (`len < 40` survives).
   - *Difference from prose*: `specs/phase1-design.md` and prompt text say "drop tokens longer than 40"; `tantivy` `RemoveLongFilter::limit(40)` drops tokens with `len >= 40` bytes before lowercasing. KeyRAG matches `tantivy`.
3. **Lowercase (`LowerCaser`)**: apply Unicode `str::to_lowercase()` to each surviving token.
4. **Stem (`Porter2` / Snowball English)**: apply the Snowball English (Porter2) stemming algorithm to each lowercased token.
   - Note: `tantivy`'s `rust-stemmers` Snowball English stemmer operates on ASCII-lowered/UTF-8 strings using the standard Snowball English Porter2 specification (`r1`/`r2`, steps `0`, `1a`, `1b`, `1c`, `2`, `3`, `4`, `5`, special words, post-`1a` invariants).

## Public API (`kr_models::analyzer`)
- `analyze_str(input: &str, out: &mut Vec<String>)`
- `analyze_to_vec(input: &str) -> Vec<String>`
- `porter2_stem(word: &str) -> String`
