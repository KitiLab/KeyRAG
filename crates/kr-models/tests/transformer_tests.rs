use kr_format::FormatError;
use kr_models::{
    DType, KrmModel, KrmWriter, SmallTransformerEncoder, StaticEmbedder, WordPieceScratch,
    WordPieceTokenizer,
};

#[global_allocator]
static GLOBAL: kr_kernels::CountingAlloc = kr_kernels::CountingAlloc;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_vocab(tokens: &[&str]) -> Vec<u8> {
    let mut pool = Vec::new();
    let mut offsets = vec![0u32];
    for &t in tokens {
        pool.extend_from_slice(t.as_bytes());
        offsets.push(pool.len() as u32);
    }
    let mut out = Vec::with_capacity(4 + offsets.len() * 4 + pool.len());
    out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&pool);
    out
}

fn build_tiny_v2(quant: &str) -> Vec<u8> {
    let tokens = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world", "key", "##rag",
    ];
    let vocab_size = tokens.len();
    let h = 8usize;
    let inter = 16usize;
    let max_pos = 16usize;
    let manifest = format!(
        "format_version=2\n\
         architecture=bert\n\
         hidden_size={h}\n\
         num_hidden_layers=1\n\
         num_attention_heads=2\n\
         intermediate_size={inter}\n\
         hidden_act=gelu\n\
         layer_norm_eps=1e-12\n\
         max_position_embeddings={max_pos}\n\
         max_seq_length={max_pos}\n\
         type_vocab_size=2\n\
         vocab_size={vocab_size}\n\
         pad_token_id=0\n\
         pooling=mean\n\
         normalize=l2\n\
         quantization={quant}\n"
    );
    let mut w = KrmWriter::new_v2();
    w.add_tensor(
        "manifest",
        DType::Bytes,
        &[manifest.len() as u32],
        manifest.into_bytes(),
    )
    .unwrap();
    w.add_tensor(
        "vocab",
        DType::Bytes,
        &[vocab_size as u32],
        pack_vocab(&tokens),
    )
    .unwrap();

    let mut emb_w = vec![0.0f32; vocab_size * h];
    for (i, v) in emb_w.iter_mut().enumerate() {
        *v = ((i % 13) as f32 - 6.0) * 0.05;
    }
    w.add_tensor(
        "emb.word",
        DType::F32,
        &[vocab_size as u32, h as u32],
        f32_bytes(&emb_w),
    )
    .unwrap();
    w.add_tensor(
        "emb.pos",
        DType::F32,
        &[max_pos as u32, h as u32],
        f32_bytes(&vec![0.01f32; max_pos * h]),
    )
    .unwrap();
    w.add_tensor(
        "emb.type",
        DType::F32,
        &[2, h as u32],
        f32_bytes(&vec![0.0f32; 2 * h]),
    )
    .unwrap();
    w.add_tensor(
        "emb.ln.w",
        DType::F32,
        &[h as u32],
        f32_bytes(&vec![1.0f32; h]),
    )
    .unwrap();
    w.add_tensor(
        "emb.ln.b",
        DType::F32,
        &[h as u32],
        f32_bytes(&vec![0.0f32; h]),
    )
    .unwrap();

    let add_lin = |wr: &mut KrmWriter, name: &str, out_d: usize, in_d: usize, seed: usize| {
        if quant == "int8_per_channel" {
            let weights: Vec<u8> = (0..out_d * in_d)
                .map(|i| (((i + seed) % 21) as i8 - 10) as u8)
                .collect();
            let scales = vec![0.02f32; out_d];
            wr.add_tensor(
                &format!("{name}.w"),
                DType::I8,
                &[out_d as u32, in_d as u32],
                weights,
            )
            .unwrap();
            wr.add_tensor(
                &format!("{name}.s"),
                DType::F32,
                &[out_d as u32],
                f32_bytes(&scales),
            )
            .unwrap();
        } else {
            let weights: Vec<f32> = (0..out_d * in_d)
                .map(|i| (((i + seed) % 21) as f32 - 10.0) * 0.02)
                .collect();
            wr.add_tensor(
                &format!("{name}.w"),
                DType::F32,
                &[out_d as u32, in_d as u32],
                f32_bytes(&weights),
            )
            .unwrap();
        }
        wr.add_tensor(
            &format!("{name}.b"),
            DType::F32,
            &[out_d as u32],
            f32_bytes(&vec![0.01f32; out_d]),
        )
        .unwrap();
    };

    add_lin(&mut w, "l0.q", h, h, 1);
    add_lin(&mut w, "l0.k", h, h, 2);
    add_lin(&mut w, "l0.v", h, h, 3);
    add_lin(&mut w, "l0.o", h, h, 4);
    w.add_tensor(
        "l0.ln1.w",
        DType::F32,
        &[h as u32],
        f32_bytes(&vec![1.0f32; h]),
    )
    .unwrap();
    w.add_tensor(
        "l0.ln1.b",
        DType::F32,
        &[h as u32],
        f32_bytes(&vec![0.0f32; h]),
    )
    .unwrap();
    add_lin(&mut w, "l0.ff1", inter, h, 5);
    add_lin(&mut w, "l0.ff2", h, inter, 6);
    w.add_tensor(
        "l0.ln2.w",
        DType::F32,
        &[h as u32],
        f32_bytes(&vec![1.0f32; h]),
    )
    .unwrap();
    w.add_tensor(
        "l0.ln2.b",
        DType::F32,
        &[h as u32],
        f32_bytes(&vec![0.0f32; h]),
    )
    .unwrap();

    w.build_to_vec().unwrap()
}

#[test]
fn test_v1_v2_compatibility_and_malformed_rejection() {
    let v2_bytes = build_tiny_v2("int8_per_channel");
    let krm = KrmModel::from_bytes(&v2_bytes).unwrap();
    assert_eq!(krm.version(), 2);

    // v1 StaticEmbedder must reject v2 clearly
    assert!(matches!(
        StaticEmbedder::from_krm(&krm),
        Err(FormatError::UnsupportedVersion(2))
    ));

    // Malformed: bad magic, bad version, header CRC, payload CRC, truncated
    let mut bad = v2_bytes.clone();
    bad[0] = b'X';
    assert!(matches!(
        SmallTransformerEncoder::from_bytes(&bad),
        Err(FormatError::BadMagic)
    ));

    let mut bad_ver = v2_bytes.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        SmallTransformerEncoder::from_bytes(&bad_ver),
        Err(FormatError::UnsupportedVersion(99))
    ));

    let mut bad_hcrc = v2_bytes.clone();
    bad_hcrc[12] ^= 0xFF;
    assert!(matches!(
        SmallTransformerEncoder::from_bytes(&bad_hcrc),
        Err(FormatError::HeaderCorrupt(_))
    ));

    let mut bad_pcrc = v2_bytes.clone();
    let manifest_off = krm.tensor("manifest").unwrap().0.offset as usize;
    bad_pcrc[manifest_off] ^= 0xFF;
    assert!(matches!(
        SmallTransformerEncoder::from_bytes(&bad_pcrc),
        Err(FormatError::SectionCrcMismatch(_))
    ));

    assert!(SmallTransformerEncoder::from_bytes(&v2_bytes[..32]).is_err());
}

#[test]
fn test_tiny_encoder_f32_i8_masking_and_zero_alloc() {
    for quant in ["none", "int8_per_channel"] {
        let bytes = build_tiny_v2(quant);
        let enc = SmallTransformerEncoder::from_bytes(&bytes).unwrap();
        let mut scratch = enc.new_scratch();
        let mut out = vec![0.0f32; enc.dim()];
        let mut out_i8 = vec![0i8; 64];

        // Warm up
        enc.encode_f32("hello world keyrag", &mut scratch, &mut out)
            .unwrap();
        let norm: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "expected unit L2 norm, got {norm}"
        );

        // Zero heap allocations on hot query path after warm-up
        kr_kernels::CountingAlloc::reset();
        kr_kernels::CountingAlloc::set_counting_thread(true);
        enc.encode_f32("hello keyrag", &mut scratch, &mut out)
            .unwrap();
        let _sc = enc
            .encode_i8("hello keyrag", &mut scratch, &mut out, &mut out_i8)
            .unwrap();
        kr_kernels::CountingAlloc::set_counting_thread(false);
        let allocs = kr_kernels::CountingAlloc::count();
        assert_eq!(allocs, 0, "query path allocated on heap");

        // Attention masking & padding parity: [CLS, hello, world, PAD, PAD] vs [CLS, hello, world]
        let mut out_unpadded = vec![0.0f32; enc.dim()];
        let mut out_padded = vec![0.0f32; enc.dim()];
        enc.encode_token_ids(&[2, 4, 5], None, &mut scratch, &mut out_unpadded)
            .unwrap();
        enc.encode_token_ids(
            &[2, 4, 5, 0, 0],
            Some(&[1, 1, 1, 0, 0]),
            &mut scratch,
            &mut out_padded,
        )
        .unwrap();
        for (a, b) in out_unpadded.iter().zip(out_padded.iter()) {
            assert!((a - b).abs() < 1e-4, "padding mask drift: {a} vs {b}");
        }

        // Token-level output checks:
        // 1. Padding tokens never emitted; matches unpadded token vectors
        let mut tok_unpad = vec![0.0f32; 8 * enc.dim()];
        let mut tok_pad = vec![0.0f32; 8 * enc.dim()];
        let n_unpad = enc
            .encode_token_ids_vectors_f32(&[2, 4, 5], None, 8, false, &mut scratch, &mut tok_unpad)
            .unwrap();
        let n_pad = enc
            .encode_token_ids_vectors_f32(
                &[2, 4, 5, 0, 0],
                Some(&[1, 1, 1, 0, 0]),
                8,
                false,
                &mut scratch,
                &mut tok_pad,
            )
            .unwrap();
        assert_eq!(n_unpad, 3);
        assert_eq!(n_pad, 3);
        for (a, b) in tok_unpad[..3 * enc.dim()]
            .iter()
            .zip(tok_pad[..3 * enc.dim()].iter())
        {
            assert!((a - b).abs() < 1e-4, "token padding drift: {a} vs {b}");
        }

        // 2. Mean-pooling raw token vectors + L2 norm equals encode_token_ids
        let mut pooled = vec![0.0f32; enc.dim()];
        for t in 0..3 {
            for d in 0..enc.dim() {
                pooled[d] += tok_unpad[t * enc.dim() + d];
            }
        }
        let norm = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
        for (p, &u) in pooled.iter().zip(out_unpadded.iter()) {
            assert!(((p / norm) - u).abs() < 1e-4);
        }

        // 3. Special-token exclusion + deterministic max_tokens cap + per-token L2 norm
        let n_content = enc
            .encode_token_vectors_f32(
                "hello world keyrag",
                2,
                false,
                true,
                &mut scratch,
                &mut tok_unpad,
            )
            .unwrap();
        assert_eq!(n_content, 2);
        for t in 0..n_content {
            let nrm: f32 = tok_unpad[t * enc.dim()..(t + 1) * enc.dim()]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            assert!((nrm - 1.0).abs() < 1e-4);
        }

        // 4. Zero heap allocations after warm-up on encode_token_vectors_f32
        kr_kernels::CountingAlloc::reset();
        kr_kernels::CountingAlloc::set_counting_thread(true);
        let _ = enc
            .encode_token_vectors_f32(
                "hello keyrag",
                8,
                false,
                false,
                &mut scratch,
                &mut tok_unpad,
            )
            .unwrap();
        kr_kernels::CountingAlloc::set_counting_thread(false);
        assert_eq!(
            kr_kernels::CountingAlloc::count(),
            0,
            "token-vector path allocated on heap"
        );
    }
}

#[test]
fn test_wordpiece_cls_sep() {
    let tok = WordPieceTokenizer::from_vocab_lines("[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nworld");
    let mut sc = WordPieceScratch::new();
    let mut ids = Vec::with_capacity(8);
    tok.encode_with_cls_sep("hello world", 8, &mut sc, &mut ids);
    assert_eq!(ids, vec![2, 4, 5, 3]);
}
