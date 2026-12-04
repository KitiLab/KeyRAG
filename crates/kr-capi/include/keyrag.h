#ifndef KEYRAG_H
#define KEYRAG_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KR_ABI_VERSION_MAJOR 0
#define KR_ABI_VERSION_MINOR 1
#define KR_ABI_VERSION_PATCH 0

typedef struct KrIndex KrIndex;

typedef enum KrStatus {
    KR_OK = 0,
    KR_ERR_NULL = 1,
    KR_ERR_INVALID_ARG = 2,
    KR_ERR_IO = 3,
    KR_ERR_CORRUPT = 4,
    KR_ERR_NOT_FOUND = 5,
    KR_ERR_BUFFER_TOO_SMALL = 6,
    KR_ERR_LOCKED = 7,
    KR_ERR_INTERNAL = 255
} KrStatus;

typedef struct KrHit {
    char external_id[256];
    float score;
    uint32_t lexical_rank;
    uint32_t dense_rank;
    uint32_t local_id;
} KrHit;

typedef struct KrStats {
    uint64_t generation;
    uint64_t num_chunks;
    uint64_t num_live;
    uint32_t num_segments;
    uint32_t dimension;
    uint32_t buffer_len;
} KrStats;

KrStatus kr_open(const char *dir, uint32_t dimension, int32_t open_mode, KrIndex **out_handle);
void kr_close(KrIndex *handle);
KrStatus kr_add(
    KrIndex *handle,
    const char *external_id,
    const char *title,
    const char *text,
    const float *vector,
    uint32_t vector_len
);
KrStatus kr_delete(KrIndex *handle, const char *external_id);
KrStatus kr_flush(KrIndex *handle);
KrStatus kr_query(
    const KrIndex *handle,
    const char *text,
    const float *vector,
    uint32_t vector_len,
    uint32_t k,
    uint32_t mode,
    KrHit *out_hits,
    uint32_t out_cap,
    uint32_t *out_len
);
KrStatus kr_stats(const KrIndex *handle, KrStats *out_stats);
KrStatus kr_trace_dump(char *out_buf, uint32_t out_cap, uint32_t *out_len);
void kr_version(uint32_t *major, uint32_t *minor, uint32_t *patch);
KrStatus kr_verify_index(const char *dir, KrStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* KEYRAG_H */
