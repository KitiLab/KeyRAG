use std::collections::HashMap;

use kr_format::FormatError;

pub const MAX_WORD_CHARS: usize = 100;

#[inline]
fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
}

#[inline]
fn is_bert_punctuation(c: char) -> bool {
    let cp = c as u32;
    if (33..=47).contains(&cp)
        || (58..=64).contains(&cp)
        || (91..=96).contains(&cp)
        || (123..=126).contains(&cp)
    {
        return true;
    }
    matches!(
        cp,
        0x00A1 | 0x00AB | 0x00B7 | 0x00BB | 0x00BF
            | 0x2010..=0x2027
            | 0x2030..=0x205E
            | 0x3001..=0x303F
            | 0xFE10..=0xFE6F
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF65
    )
}

#[inline]
fn strip_latin_accent(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'ď' | 'đ' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'ĥ' | 'ħ' => 'h',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => 'i',
        'ĵ' => 'j',
        'ķ' => 'k',
        'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' => 'l',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => 'o',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'ţ' | 'ť' | 'ŧ' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'ŵ' => 'w',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        _ => c,
    }
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    ('\u{0300}'..='\u{036F}').contains(&c)
}

pub struct WordPieceScratch {
    norm: String,
    word_buf: String,
    sub_buf: String,
}

impl Default for WordPieceScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl WordPieceScratch {
    pub fn new() -> Self {
        Self {
            norm: String::with_capacity(1024),
            word_buf: String::with_capacity(256),
            sub_buf: String::with_capacity(256),
        }
    }
}

pub struct WordPieceTokenizer {
    vocab: HashMap<String, u32>,
    unk_id: u32,
    cls_id: u32,
    sep_id: u32,
    pad_id: u32,
}

impl WordPieceTokenizer {
    pub fn from_vocab_tensor(bytes: &[u8]) -> Result<Self, FormatError> {
        if bytes.len() < 8 {
            return Err(FormatError::SectionMalformed("vocab tensor too small"));
        }
        let count = u32::from_le_bytes(
            bytes[0..4]
                .try_into()
                .map_err(|_| FormatError::SectionMalformed("vocab count"))?,
        ) as usize;
        let offs_bytes = (count + 1)
            .checked_mul(4)
            .ok_or(FormatError::SectionMalformed("vocab offsets overflow"))?;
        let pool_start = 4usize
            .checked_add(offs_bytes)
            .ok_or(FormatError::SectionMalformed("vocab pool_start overflow"))?;
        if bytes.len() < pool_start {
            return Err(FormatError::SectionMalformed("vocab offsets truncated"));
        }
        let mut offsets = Vec::with_capacity(count + 1);
        for i in 0..=count {
            let off = 4 + i * 4;
            let v = u32::from_le_bytes(
                bytes[off..off + 4]
                    .try_into()
                    .map_err(|_| FormatError::SectionMalformed("vocab offset"))?,
            ) as usize;
            offsets.push(v);
        }
        let pool = &bytes[pool_start..];
        let mut vocab = HashMap::with_capacity(count);
        for i in 0..count {
            let s = offsets[i];
            let e = offsets[i + 1];
            if e < s || e > pool.len() {
                return Err(FormatError::SectionMalformed("vocab token out of bounds"));
            }
            let tok = std::str::from_utf8(&pool[s..e])
                .map_err(|_| FormatError::SectionMalformed("vocab token invalid UTF-8"))?;
            vocab.insert(tok.to_owned(), i as u32);
        }
        let unk_id = vocab.get("[UNK]").copied().unwrap_or(100);
        let cls_id = vocab.get("[CLS]").copied().unwrap_or(101);
        let sep_id = vocab.get("[SEP]").copied().unwrap_or(102);
        let pad_id = vocab.get("[PAD]").copied().unwrap_or(0);
        Ok(Self {
            vocab,
            unk_id,
            cls_id,
            sep_id,
            pad_id,
        })
    }

    pub fn from_vocab_lines(text: &str) -> Self {
        let mut vocab = HashMap::new();
        for (i, line) in text.lines().enumerate() {
            vocab.insert(line.to_owned(), i as u32);
        }
        let unk_id = vocab.get("[UNK]").copied().unwrap_or(100);
        let cls_id = vocab.get("[CLS]").copied().unwrap_or(101);
        let sep_id = vocab.get("[SEP]").copied().unwrap_or(102);
        let pad_id = vocab.get("[PAD]").copied().unwrap_or(0);
        Self {
            vocab,
            unk_id,
            cls_id,
            sep_id,
            pad_id,
        }
    }

    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    pub fn cls_id(&self) -> u32 {
        self.cls_id
    }

    pub fn sep_id(&self) -> u32 {
        self.sep_id
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    pub fn encode_with_cls_sep(
        &self,
        text: &str,
        max_seq_len: usize,
        scratch: &mut WordPieceScratch,
        out_ids: &mut Vec<u32>,
    ) {
        self.tokenize_with_scratch(text, scratch, out_ids);
        let max_tokens = max_seq_len.saturating_sub(2);
        if out_ids.len() > max_tokens {
            out_ids.truncate(max_tokens);
        }
        if max_seq_len >= 2 {
            out_ids.insert(0, self.cls_id);
            out_ids.push(self.sep_id);
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn tokenize(&self, text: &str, out_ids: &mut Vec<u32>) {
        let mut scratch = WordPieceScratch::new();
        self.tokenize_with_scratch(text, &mut scratch, out_ids);
    }

    pub fn tokenize_with_scratch(
        &self,
        text: &str,
        scratch: &mut WordPieceScratch,
        out_ids: &mut Vec<u32>,
    ) {
        out_ids.clear();
        scratch.norm.clear();

        // 1. Clean text, pad CJK, lowercase, strip Latin accents, split punctuation with spaces
        for ch in text.chars() {
            if ch == '\0'
                || ch == '\u{FFFD}'
                || matches!(ch, '\u{200B}'..='\u{200F}' | '\u{FEFF}' | '\u{00AD}')
            {
                continue;
            }
            if ch.is_whitespace() || (ch.is_control() && ch != '\t' && ch != '\n' && ch != '\r') {
                if ch.is_control() && !ch.is_whitespace() {
                    continue;
                }
                scratch.norm.push(' ');
                continue;
            }
            if is_cjk(ch) {
                scratch.norm.push(' ');
                scratch.norm.push(ch);
                scratch.norm.push(' ');
                continue;
            }
            for lc in ch.to_lowercase() {
                if is_combining_mark(lc) {
                    continue;
                }
                let base = strip_latin_accent(lc);
                if is_bert_punctuation(base) {
                    scratch.norm.push(' ');
                    scratch.norm.push(base);
                    scratch.norm.push(' ');
                } else {
                    scratch.norm.push(base);
                }
            }
        }

        // 2. Greedy longest-match WordPiece per whitespace token
        for word in scratch.norm.split_whitespace() {
            if word.chars().count() > MAX_WORD_CHARS {
                out_ids.push(self.unk_id);
                continue;
            }
            scratch.word_buf.clear();
            scratch.word_buf.push_str(word);
            let bytes = scratch.word_buf.as_bytes();
            let len = bytes.len();
            let mut start = 0usize;
            let mut is_bad = false;
            let saved_len = out_ids.len();

            while start < len {
                let mut end = len;
                let mut found: Option<u32> = None;
                while start < end {
                    if !scratch.word_buf.is_char_boundary(end) {
                        end -= 1;
                        continue;
                    }
                    let slice = &scratch.word_buf[start..end];
                    let id = if start == 0 {
                        self.vocab.get(slice).copied()
                    } else {
                        scratch.sub_buf.clear();
                        scratch.sub_buf.push_str("##");
                        scratch.sub_buf.push_str(slice);
                        self.vocab.get(&scratch.sub_buf).copied()
                    };
                    if let Some(tid) = id {
                        found = Some(tid);
                        break;
                    }
                    end -= 1;
                }
                if let Some(tid) = found {
                    out_ids.push(tid);
                    start = end;
                } else {
                    is_bad = true;
                    break;
                }
            }

            if is_bad {
                out_ids.truncate(saved_len);
                out_ids.push(self.unk_id);
            }
        }
    }
}
