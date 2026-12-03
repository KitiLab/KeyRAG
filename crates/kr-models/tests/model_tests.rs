use kr_models::krm::{DType, KrmModel, KrmWriter};
use kr_models::static_embedder::{StaticEmbedScratch, StaticEmbedder};
use kr_models::wordpiece::WordPieceTokenizer;

fn make_test_krm() -> Vec<u8> {
    let vocab_tokens = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world", "##s", "test", "cafe",
    ];
    let mut pool = Vec::new();
    let mut offsets = vec![0u32];
    for t in &vocab_tokens {
        pool.extend_from_slice(t.as_bytes());
        offsets.push(pool.len() as u32);
    }
    let mut vocab_bytes = Vec::new();
    vocab_bytes.extend_from_slice(&(vocab_tokens.len() as u32).to_le_bytes());
    for o in offsets {
        vocab_bytes.extend_from_slice(&o.to_le_bytes());
    }
    vocab_bytes.extend_from_slice(&pool);

    let dim = 64usize;
    let mut emb = vec![0i8; vocab_tokens.len() * dim];
    let mut scales = vec![0.0f32; vocab_tokens.len()];
    let mut weights = vec![1.0f32; vocab_tokens.len()];
    weights[0] = 0.0;
    weights[1] = 0.5;
    for (ti, sc) in scales.iter_mut().enumerate() {
        *sc = 0.01 * ((ti + 1) as f32);
        for d in 0..dim {
            emb[ti * dim + d] = (((ti * 17 + d * 13) % 253) as i32 - 126) as i8;
        }
    }

    let emb_u8: Vec<u8> = emb.iter().map(|&x| x as u8).collect();
    let sc_u8: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
    let w_u8: Vec<u8> = weights.iter().flat_map(|x| x.to_le_bytes()).collect();

    let mut kw = KrmWriter::new();
    kw.add_tensor(
        "vocab",
        DType::Bytes,
        &[vocab_tokens.len() as u32],
        vocab_bytes,
    )
    .unwrap();
    kw.add_tensor(
        "embeddings",
        DType::I8,
        &[vocab_tokens.len() as u32, dim as u32],
        emb_u8,
    )
    .unwrap();
    kw.add_tensor("scales", DType::F32, &[vocab_tokens.len() as u32], sc_u8)
        .unwrap();
    kw.add_tensor("weights", DType::F32, &[vocab_tokens.len() as u32], w_u8)
        .unwrap();
    kw.build_to_vec().unwrap()
}

#[test]
fn test_krm_roundtrip_and_crc_detection() {
    let mut bytes = make_test_krm();
    let m = KrmModel::from_bytes(&bytes).unwrap();
    m.verify_all().unwrap();
    assert!(m.tensor("vocab").is_some());
    assert!(m.tensor("embeddings").is_some());

    // Flip a byte in embeddings payload -> verify_all must fail
    let (desc, _) = m.tensor("embeddings").unwrap();
    let off = desc.offset as usize;
    bytes[off] ^= 0x01;
    let m2 = KrmModel::from_bytes(&bytes).unwrap();
    assert!(m2.verify_all().is_err());
}

#[test]
fn test_wordpiece_edge_cases() {
    let vocab_txt = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nworld\n##s\ncafe\n你\n好\n";
    let tok = WordPieceTokenizer::from_vocab_lines(vocab_txt);
    let mut ids = Vec::new();

    // Known + continuation
    tok.tokenize("Hello worlds!", &mut ids);
    assert_eq!(ids, vec![4, 5, 6, 1]);

    // Empty
    tok.tokenize("", &mut ids);
    assert!(ids.is_empty());

    // Very long (>100 chars) -> [UNK]
    tok.tokenize(&"a".repeat(101), &mut ids);
    assert_eq!(ids, vec![1]);

    // Unknown token
    tok.tokenize("xyzzy", &mut ids);
    assert_eq!(ids, vec![1]);

    // Unicode accents + CJK
    tok.tokenize("Café 你好", &mut ids);
    assert_eq!(ids, vec![7, 8, 9]);
}

#[test]
fn test_static_embedder_determinism_and_reference() {
    let bytes = make_test_krm();
    let emb = StaticEmbedder::from_bytes(&bytes).unwrap();
    let mut scratch = StaticEmbedScratch::new(emb.dim());
    let mut out1 = vec![0.0f32; emb.dim()];
    let mut out2 = vec![0.0f32; emb.dim()];

    emb.embed_f32("hello worlds café", &mut scratch, &mut out1)
        .unwrap();
    emb.embed_f32("hello worlds café", &mut scratch, &mut out2)
        .unwrap();
    assert_eq!(out1, out2);
    let norm: f32 = out1.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);

    // Empty input -> zero vector
    emb.embed_f32("", &mut scratch, &mut out1).unwrap();
    assert!(out1.iter().all(|&x| x == 0.0));

    // Straightforward reference check
    let mut ids = Vec::new();
    emb.tokenizer().tokenize("hello test", &mut ids);
    assert_eq!(ids, vec![4, 7]);
    let mut out_i8 = vec![0i8; 64];
    let qsc = emb
        .embed_i8("hello test", &mut scratch, &mut out1, &mut out_i8)
        .unwrap();
    assert!(qsc > 0.0);
}
