#include "kr_kernels_internal.h"
#include <immintrin.h>

void kr_bitmap_and_avx2(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words) {
    size_t i = 0;
    for (; i + 4 <= n_words; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_and_si256(va, vb));
    }
    for (; i < n_words; i++) dst[i] = a[i] & b[i];
}

void kr_bitmap_or_avx2(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words) {
    size_t i = 0;
    for (; i + 4 <= n_words; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_or_si256(va, vb));
    }
    for (; i < n_words; i++) dst[i] = a[i] | b[i];
}

void kr_bitmap_andnot_avx2(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words) {
    size_t i = 0;
    for (; i + 4 <= n_words; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_andnot_si256(vb, va));
    }
    for (; i < n_words; i++) dst[i] = a[i] & ~b[i];
}

uint64_t kr_bitmap_popcount_avx2(const uint64_t * restrict a, size_t n_words) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n_words; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i lo = _mm256_and_si256(v, low_mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
    }
    uint64_t total = (uint64_t)_mm256_extract_epi64(acc, 0) + (uint64_t)_mm256_extract_epi64(acc, 1) +
                     (uint64_t)_mm256_extract_epi64(acc, 2) + (uint64_t)_mm256_extract_epi64(acc, 3);
    for (; i < n_words; i++) {
        total += (uint64_t)__builtin_popcountll(a[i]);
    }
    return total;
}

size_t kr_bitmap_iterate_avx2(const uint64_t * restrict a, size_t n_words, uint32_t * restrict out_ids, size_t max_ids) {
    size_t out = 0;
    size_t w = 0;
    for (; w + 4 <= n_words && out < max_ids; w += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(a + w));
        if (_mm256_testz_si256(v, v)) continue;
        for (size_t k = 0; k < 4 && out < max_ids; k++) {
            uint64_t word = a[w + k];
            uint32_t base = (uint32_t)((w + k) * 64);
            while (word != 0 && out < max_ids) {
                uint32_t bit = (uint32_t)__builtin_ctzll(word);
                out_ids[out++] = base + bit;
                word &= word - 1ULL;
            }
        }
    }
    for (; w < n_words && out < max_ids; w++) {
        uint64_t word = a[w];
        uint32_t base = (uint32_t)(w * 64);
        while (word != 0 && out < max_ids) {
            uint32_t bit = (uint32_t)__builtin_ctzll(word);
            out_ids[out++] = base + bit;
            word &= word - 1ULL;
        }
    }
    return out;
}
