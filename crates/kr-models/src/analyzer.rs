use std::borrow::Cow;

pub struct AnalyzerScratch {
    pub tokens: Vec<String>,
    chars: Vec<char>,
    lower_buf: String,
    stem_buf: String,
}

impl Default for AnalyzerScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl AnalyzerScratch {
    pub fn new() -> Self {
        Self {
            tokens: (0..256).map(|_| String::with_capacity(32)).collect(),
            chars: Vec::with_capacity(64),
            lower_buf: String::with_capacity(64),
            stem_buf: String::with_capacity(64),
        }
    }
}

/// Zero-allocation analysis into `scratch.tokens[..count]`. Returns `count`.
pub fn analyze_into_scratch(input: &str, scratch: &mut AnalyzerScratch) -> usize {
    let mut count = 0usize;
    let mut start: Option<usize> = None;
    for (idx, ch) in input.char_indices() {
        if ch.is_alphanumeric() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            if push_token_scratch(&input[s..idx], scratch, count) {
                count += 1;
            }
        }
    }
    if let Some(s) = start {
        if push_token_scratch(&input[s..], scratch, count) {
            count += 1;
        }
    }
    count
}

fn push_token_scratch(raw: &str, scratch: &mut AnalyzerScratch, idx: usize) -> bool {
    if raw.len() >= 40 {
        return false;
    }
    scratch.lower_buf.clear();
    for ch in raw.chars() {
        for lc in ch.to_lowercase() {
            scratch.lower_buf.push(lc);
        }
    }
    porter2_stem_into(
        &scratch.lower_buf,
        &mut scratch.chars,
        &mut scratch.stem_buf,
    );
    if idx >= scratch.tokens.len() {
        scratch.tokens.push(String::with_capacity(32));
    }
    scratch.tokens[idx].clear();
    scratch.tokens[idx].push_str(&scratch.stem_buf);
    true
}

pub fn analyze_to_vec(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    analyze_str(input, &mut out);
    out
}

pub fn analyze_str(input: &str, out: &mut Vec<String>) {
    out.clear();
    let mut start: Option<usize> = None;
    for (idx, ch) in input.char_indices() {
        if ch.is_alphanumeric() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            push_token(&input[s..idx], out);
        }
    }
    if let Some(s) = start {
        push_token(&input[s..], out);
    }
}

fn push_token(raw: &str, out: &mut Vec<String>) {
    // Match tantivy RemoveLongFilter::limit(40): drops tokens with byte len >= 40 before lowercasing.
    if raw.len() >= 40 {
        return;
    }
    let lower = if raw.is_ascii() {
        Cow::Owned(raw.to_ascii_lowercase())
    } else {
        Cow::Owned(raw.to_lowercase())
    };
    out.push(porter2_stem(&lower));
}

#[inline]
fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

#[inline]
fn is_double(w: &[char]) -> bool {
    w.len() >= 2
        && w[w.len() - 1] == w[w.len() - 2]
        && matches!(
            w[w.len() - 1],
            'b' | 'd' | 'f' | 'g' | 'm' | 'n' | 'p' | 'r' | 't'
        )
        && !(w.len() == 3 && is_vowel(w[0]))
}

#[inline]
fn is_li_ending(c: char) -> bool {
    matches!(c, 'c' | 'd' | 'e' | 'g' | 'h' | 'k' | 'm' | 'n' | 'r' | 't')
}

fn is_short_syllable(w: &[char], idx: usize) -> bool {
    if idx == 0 {
        w.len() >= 2 && is_vowel(w[0]) && !is_vowel(w[1])
    } else {
        idx + 1 < w.len()
            && !is_vowel(w[idx - 1])
            && is_vowel(w[idx])
            && !is_vowel(w[idx + 1])
            && !matches!(w[idx + 1], 'w' | 'x' | 'Y')
    }
}

fn is_short_word(w: &[char], r1: usize) -> bool {
    if r1 < w.len() {
        return false;
    }
    if w.len() == 2 {
        return is_vowel(w[0]) && !is_vowel(w[1]);
    }
    if w.len() >= 3 {
        return is_short_syllable(w, w.len() - 2);
    }
    false
}

#[inline]
fn starts_with_chars(w: &[char], p: &str) -> bool {
    w.len() >= p.len() && w.iter().zip(p.chars()).all(|(&a, b)| a == b)
}

#[inline]
fn ends_with_chars(w: &[char], s: &str) -> bool {
    let n = s.chars().count();
    w.len() >= n && w[w.len() - n..].iter().zip(s.chars()).all(|(&a, b)| a == b)
}

#[inline]
fn eq_chars(w: &[char], s: &str) -> bool {
    w.len() == s.chars().count() && w.iter().zip(s.chars()).all(|(&a, b)| a == b)
}

fn find_r1_r2(w: &[char]) -> (usize, usize) {
    let mut r1 = w.len();
    const R1_PREFIXES: &[&str] = &[
        "gener", "commun", "arsen", "past", "univers", "later", "emerg", "organ", "inter",
    ];
    if let Some(p) = R1_PREFIXES.iter().find(|&&p| starts_with_chars(w, p)) {
        r1 = p.len();
    } else {
        let mut i = 0;
        while i < w.len() && !is_vowel(w[i]) {
            i += 1;
        }
        while i < w.len() && is_vowel(w[i]) {
            i += 1;
        }
        if i < w.len() {
            r1 = i + 1;
        }
    }

    let mut r2 = w.len();
    let mut i = r1;
    while i < w.len() && !is_vowel(w[i]) {
        i += 1;
    }
    while i < w.len() && is_vowel(w[i]) {
        i += 1;
    }
    if i < w.len() {
        r2 = i + 1;
    }
    (r1, r2)
}

/// Snowball English (Porter2) stemmer.
pub fn porter2_stem(word: &str) -> String {
    let mut chars = Vec::with_capacity(word.len());
    let mut out = String::with_capacity(word.len());
    porter2_stem_into(word, &mut chars, &mut out);
    out
}

pub fn porter2_stem_into(word: &str, w: &mut Vec<char>, out: &mut String) {
    out.clear();
    w.clear();
    w.extend(word.chars());
    if w.len() <= 2 {
        out.push_str(word);
        return;
    }

    // Special words
    match word {
        "skis" => {
            out.push_str("ski");
            return;
        }
        "skies" => {
            out.push_str("sky");
            return;
        }
        "dying" => {
            out.push_str("die");
            return;
        }
        "lying" => {
            out.push_str("lie");
            return;
        }
        "tying" => {
            out.push_str("tie");
            return;
        }
        "idly" => {
            out.push_str("idl");
            return;
        }
        "gently" => {
            out.push_str("gentl");
            return;
        }
        "ugly" => {
            out.push_str("ugli");
            return;
        }
        "early" => {
            out.push_str("earli");
            return;
        }
        "only" => {
            out.push_str("onli");
            return;
        }
        "singly" => {
            out.push_str("singl");
            return;
        }
        "sky" | "news" | "howe" | "atlas" | "cosmos" | "bias" | "andes" => {
            out.push_str(word);
            return;
        }
        _ => {}
    }

    // Initial apostrophe
    if w.first() == Some(&'\'') {
        w.remove(0);
    }
    if w.len() <= 2 {
        for &c in w.iter() {
            out.push(c);
        }
        return;
    }

    // Mark consonant y as Y
    if w[0] == 'y' {
        w[0] = 'Y';
    }
    for i in 1..w.len() {
        if w[i] == 'y' && is_vowel(w[i - 1]) {
            w[i] = 'Y';
        }
    }

    let (r1, r2) = find_r1_r2(w);

    // Step 0
    if ends_with_chars(w, "'s'") {
        w.truncate(w.len() - 3);
    } else if ends_with_chars(w, "'s") {
        w.truncate(w.len() - 2);
    } else if ends_with_chars(w, "'") {
        w.truncate(w.len() - 1);
    }

    // Step 1a
    if ends_with_chars(w, "sses") {
        w.truncate(w.len() - 2);
    } else if ends_with_chars(w, "ied") || ends_with_chars(w, "ies") {
        let len = w.len();
        if len > 4 {
            w.truncate(len - 2);
        } else {
            w.truncate(len - 1);
        }
    } else if ends_with_chars(w, "us") || ends_with_chars(w, "ss") {
        // do nothing
    } else if ends_with_chars(w, "s") && w.len() >= 3 {
        let has_vowel = w[..w.len() - 2].iter().any(|&c| is_vowel(c));
        if has_vowel {
            w.pop();
        }
    }

    // Invariants after step 1a
    if [
        "inning", "outing", "canning", "herring", "earring", "proceed", "exceed", "succeed",
        "evening",
    ]
    .iter()
    .any(|&s| eq_chars(w, s))
    {
        for c in w.iter_mut() {
            if *c == 'Y' {
                *c = 'y';
            }
        }
        for &c in w.iter() {
            out.push(c);
        }
        return;
    }

    // Step 1b
    let mut step1b_deleted = false;
    if ends_with_chars(w, "eedly") {
        if w.len() - 5 >= r1 {
            w.truncate(w.len() - 3);
        }
    } else if ends_with_chars(w, "eed") {
        if w.len() - 3 >= r1 {
            w.truncate(w.len() - 1);
        }
    } else {
        let suf_len = if ends_with_chars(w, "ingly") {
            5
        } else if ends_with_chars(w, "edly") {
            4
        } else if ends_with_chars(w, "ing") {
            3
        } else if ends_with_chars(w, "ed") {
            2
        } else {
            0
        };
        if suf_len > 0 && w[..w.len() - suf_len].iter().any(|&c| is_vowel(c)) {
            w.truncate(w.len() - suf_len);
            step1b_deleted = true;
        }
    }

    if step1b_deleted {
        if ends_with_chars(w, "at") || ends_with_chars(w, "bl") || ends_with_chars(w, "iz") {
            w.push('e');
        } else if is_double(w) {
            w.pop();
        } else if is_short_word(w, r1) {
            w.push('e');
        }
    }

    // Step 1c
    if w.len() > 2 && matches!(w.last(), Some('y' | 'Y')) && !is_vowel(w[w.len() - 2]) {
        let last = w.len() - 1;
        w[last] = 'i';
    }

    // Step 2
    const STEP2: &[(&str, &str)] = &[
        ("ational", "ate"),
        ("fulness", "ful"),
        ("iveness", "ive"),
        ("ization", "ize"),
        ("ousness", "ous"),
        ("biliti", "ble"),
        ("lessli", "less"),
        ("tional", "tion"),
        ("alism", "al"),
        ("aliti", "al"),
        ("ation", "ate"),
        ("entli", "ent"),
        ("fulli", "ful"),
        ("iviti", "ive"),
        ("ousli", "ous"),
        ("abli", "able"),
        ("alli", "al"),
        ("anci", "ance"),
        ("ator", "ate"),
        ("enci", "ence"),
        ("izer", "ize"),
        ("bli", "ble"),
        ("ogi", "og"),
        ("li", ""),
    ];
    for &(suf, rep) in STEP2 {
        if ends_with_chars(w, suf) {
            let base = w.len() - suf.len();
            if base >= r1 {
                if suf == "ogi" {
                    if base > 0 && w[base - 1] == 'l' {
                        w.truncate(base);
                        w.extend(rep.chars());
                    }
                } else if suf == "li" {
                    if base > 0 && is_li_ending(w[base - 1]) {
                        w.truncate(base);
                    }
                } else {
                    w.truncate(base);
                    w.extend(rep.chars());
                }
            }
            break;
        }
    }

    // Step 3
    const STEP3: &[(&str, &str, bool)] = &[
        ("ational", "ate", false),
        ("tional", "tion", false),
        ("alize", "al", false),
        ("ative", "", true),
        ("icate", "ic", false),
        ("iciti", "ic", false),
        ("ical", "ic", false),
        ("ness", "", false),
        ("ful", "", false),
    ];
    for &(suf, rep, need_r2) in STEP3 {
        if ends_with_chars(w, suf) {
            let base = w.len() - suf.len();
            let region = if need_r2 { r2 } else { r1 };
            if base >= region {
                w.truncate(base);
                w.extend(rep.chars());
            }
            break;
        }
    }

    // Step 4
    const STEP4: &[&str] = &[
        "ement", "ance", "ence", "able", "ible", "ment", "ant", "ent", "ism", "ate", "iti", "ous",
        "ive", "ize", "ion", "ist", "al", "er", "ic",
    ];
    for &suf in STEP4 {
        if ends_with_chars(w, suf) {
            let base = w.len() - suf.len();
            if base >= r2 {
                if suf == "ion" {
                    if base > 0 && matches!(w[base - 1], 's' | 't') {
                        w.truncate(base);
                    }
                } else if suf == "ist" {
                    if base >= 3 && ends_with_chars(&w[..base], "log") {
                        w.truncate(base);
                    }
                } else {
                    w.truncate(base);
                }
            }
            break;
        }
    }

    // Step 5
    if ends_with_chars(w, "e") {
        let base = w.len() - 1;
        if base >= r2 || (base >= r1 && !is_short_word(&w[..base], r1)) {
            w.pop();
        }
    } else if ends_with_chars(w, "l") {
        let base = w.len() - 1;
        if base >= r2 && base > 0 && w[base - 1] == 'l' {
            w.pop();
        }
    }

    for c in w.iter_mut() {
        if *c == 'Y' {
            *c = 'y';
        }
    }

    for &c in w.iter() {
        out.push(c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_analyzer_basics() {
        assert_eq!(
            analyze_to_vec("Running tests, 123!"),
            vec!["run", "test", "123"]
        );
        assert_eq!(analyze_to_vec(&"a".repeat(39)).len(), 1);
        assert_eq!(analyze_to_vec(&"a".repeat(40)).len(), 0);
        assert_eq!(porter2_stem("consolidate"), "consolid");
        assert_eq!(porter2_stem("consignment"), "consign");
        assert_eq!(porter2_stem("kneading"), "knead");
        assert_eq!(porter2_stem("skies"), "sky");
    }
}
