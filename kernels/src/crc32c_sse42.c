#include "kr_kernels_internal.h"
#include <nmmintrin.h>
#include <string.h>

uint32_t kr_crc32c_sse42(uint32_t init_crc, const uint8_t * data, size_t len) {
    uint64_t crc = (uint64_t)(~init_crc);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, data + i, 8);
        crc = _mm_crc32_u64(crc, w);
    }
    uint32_t c32 = (uint32_t)crc;
    for (; i < len; i++) {
        c32 = _mm_crc32_u8(c32, data[i]);
    }
    return ~c32;
}
