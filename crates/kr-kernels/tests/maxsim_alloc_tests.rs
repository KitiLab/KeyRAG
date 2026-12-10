#[cfg(not(miri))]
#[global_allocator]
static GLOBAL: kr_kernels::CountingAlloc = kr_kernels::CountingAlloc;

#[cfg(not(miri))]
#[test]
fn test_maxsim_zero_heap_allocations() {
    let q = vec![17i8; 16 * 384];
    let qs = vec![0.02f32; 16];
    let d = vec![-11i8; 32 * 384];
    let d_u8: Vec<u8> = d.iter().map(|&x| x as u8).collect();
    let ds = vec![0.03f32; 32];

    let _ = kr_kernels::i8_maxsim(&q, &qs, 16, &d, &ds, 32, 384).unwrap();
    let _ = kr_kernels::i8_maxsim_bytes(&q, &qs, 16, &d_u8, &ds, 32, 384).unwrap();

    kr_kernels::CountingAlloc::reset();
    kr_kernels::CountingAlloc::set_counting_thread(true);
    for _ in 0..100 {
        let s1 = kr_kernels::i8_maxsim(&q, &qs, 16, &d, &ds, 32, 384).unwrap();
        let s2 = kr_kernels::i8_maxsim_bytes(&q, &qs, 16, &d_u8, &ds, 32, 384).unwrap();
        assert!((s1 - s2).abs() <= 1e-6);
    }
    kr_kernels::CountingAlloc::set_counting_thread(false);
    assert_eq!(
        kr_kernels::CountingAlloc::count(),
        0,
        "MaxSim wrapper allocated on heap"
    );
}
