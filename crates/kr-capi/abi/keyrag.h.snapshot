#ifndef KEYRAG_H
#define KEYRAG_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KR_ABI_VERSION_MAJOR 0
#define KR_ABI_VERSION_MINOR 3
#define KR_ABI_VERSION_PATCH 0

/* Sentinel stored in an optional rank field when the retriever that would
   fill it produced no candidate for that hit. */
#define KR_RANK_NONE 0xFFFFFFFFu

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
    KR_ERR_PRINCIPAL_REQUIRED = 8,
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

/* Opens or creates an index directory. An access mode of 0 makes a newly
   created index restricted (every query needs a principal); non-zero makes it
   open. An existing index keeps the access mode stored in its manifest. On
   success the handle is written to out_handle. */
KrStatus kr_open(const char *dir, uint32_t dimension, int32_t access_mode, KrIndex **out_handle);

/* Releases an index handle. The handle must not be used afterwards.
   Closing the same handle twice is undefined behaviour (it is a double free);
   callers must set their pointer to NULL after the first close. */
KrStatus kr_close(KrIndex *handle);

/* Adds a document. A null title means "no title". A null vector with a zero
   vector_len means "no embedding". groups is null or an array of group_count
   group ids; a document with no groups is public, and a grouped document is
   rejected on an open index. */
KrStatus kr_add(
    KrIndex *handle,
    const char *external_id,
    const char *title,
    const char *text,
    const float *vector,
    uint32_t vector_len,
    const uint32_t *groups,
    uint32_t group_count
);

/* Deletes a document by external id. */
KrStatus kr_delete(KrIndex *handle, const char *external_id);

/* Rebuilds the in-memory buffer segment and republishes the reader snapshot
   without writing to disk. */
KrStatus kr_refresh(KrIndex *handle);

/* Flushes the write buffer to a new segment and commits it to disk. */
KrStatus kr_flush(KrIndex *handle);

/* Runs a query. The mode is 0 for hybrid, 1 for lexical and 2 for dense.
   principal is null (no principal) or an array of principal_count group ids;
   a non-null pointer with a zero count is the empty principal, which sees only
   public chunks. A restricted index without a principal returns
   KR_ERR_PRINCIPAL_REQUIRED. The hits are written into the caller-owned
   out_hits buffer. When out_cap is too small, the required number of hits is
   written to out_len, the buffer is left untouched and
   KR_ERR_BUFFER_TOO_SMALL is returned. */
KrStatus kr_query(
    const KrIndex *handle,
    const char *text,
    const float *vector,
    uint32_t vector_len,
    uint32_t k,
    uint32_t mode,
    const uint32_t *principal,
    uint32_t principal_count,
    KrHit *out_hits,
    uint32_t out_cap,
    uint32_t *out_len
);

/* Writes aggregate counters about an index into a caller-owned struct. */
KrStatus kr_stats(const KrIndex *handle, KrStats *out_stats);

/* Writes the trace of the most recent query as a NUL-terminated JSON
   document into a caller-owned buffer. out_len receives the number of bytes
   required, including the NUL terminator. When out_cap is too small the
   buffer is left untouched and KR_ERR_BUFFER_TOO_SMALL is returned. */
KrStatus kr_trace_dump(const KrIndex *handle, char *out_buf, uint32_t out_cap, uint32_t *out_len);

/* Writes the ABI version triple. All three pointers must be non-null. */
KrStatus kr_version(uint32_t *major, uint32_t *minor, uint32_t *patch);

/* Verifies an index directory on disk and reports its counters. A null
   out_stats verifies without reporting. */
KrStatus kr_verify_index(const char *dir, KrStats *out_stats);

/* Returns the message of a status code. The string is static and must not be
   freed by the caller. */
const char *kr_error_string(int32_t status);

#ifdef __cplusplus
}
#endif

#endif /* KEYRAG_H */
