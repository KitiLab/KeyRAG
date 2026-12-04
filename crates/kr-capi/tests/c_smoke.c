/* C smoke test for the KeyRAG C ABI.
 *
 * Usage: c_smoke <index-dir>
 *
 * Exercises the whole surface of keyrag.h: open, add 100 documents, flush,
 * stats, query (including the too-small-buffer contract and the optional
 * rank sentinel), trace dump, delete, reopen, refresh, verify and close.
 *
 * The test is compiled with -std=c11 -pedantic -Wall -Wextra -Werror by
 * scripts/ci/run-c-smoke.sh, with gcc and with clang, and optionally under
 * AddressSanitizer and UndefinedBehaviorSanitizer.
 */

#include "keyrag.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIM 8
#define DOC_COUNT 100
#define TOP_K 10
#define DELETE_ID "doc-050"

static int fail(const char *file, int line, const char *expr) {
    fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expr);
    return 1;
}

#define REQUIRE(cond)                    \
    do {                                 \
        if (!(cond)) {                   \
            return fail(__FILE__, __LINE__, #cond); \
        }                                \
    } while (0)

static int fail_status(const char *file, int line, const char *what, KrStatus status) {
    fprintf(stderr, "FAIL %s:%d: %s -> %s\n", file, line, what,
            kr_error_string((int32_t)status));
    return 1;
}

#define CHECK_STATUS(expr, what)                                  \
    do {                                                          \
        KrStatus kr_status_ = (expr);                             \
        if (kr_status_ != KR_OK) {                                \
            return fail_status(__FILE__, __LINE__, (what), kr_status_); \
        }                                                         \
    } while (0)

static void fill_vector(int index, float *out) {
    int d;
    for (d = 0; d < DIM; d++) {
        out[d] = (float)((index + 1) * (d + 1)) * 0.01f;
    }
}

int main(int argc, char **argv) {
    uint32_t major = 0;
    uint32_t minor = 0;
    uint32_t patch = 0;
    KrIndex *idx = NULL;
    KrIndex *reopened = NULL;
    KrStats stats;
    KrHit hits[TOP_K];
    float vec[DIM];
    uint32_t n = 0;
    uint32_t needed = 0;
    uint32_t trace_len = 0;
    char *trace = NULL;
    int i;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <index-dir>\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];

    CHECK_STATUS(kr_version(&major, &minor, &patch), "kr_version");
    REQUIRE(major == KR_ABI_VERSION_MAJOR);
    REQUIRE(minor == KR_ABI_VERSION_MINOR);
    REQUIRE(patch == KR_ABI_VERSION_PATCH);

    CHECK_STATUS(kr_open(dir, DIM, 1, &idx), "kr_open");
    REQUIRE(idx != NULL);

    for (i = 0; i < DOC_COUNT; i++) {
        char id[32];
        char text[128];
        snprintf(id, sizeof(id), "doc-%03d", i);
        snprintf(text, sizeof(text),
                 "document number %d about rust and the c abi integration", i);
        fill_vector(i, vec);
        CHECK_STATUS(kr_add(idx, id, "Title", text, vec, DIM), "kr_add");
    }

    CHECK_STATUS(kr_flush(idx), "kr_flush");
    CHECK_STATUS(kr_stats(idx, &stats), "kr_stats");
    REQUIRE(stats.num_live == (uint64_t)DOC_COUNT);
    REQUIRE(stats.dimension == (uint32_t)DIM);

    fill_vector(0, vec);
    CHECK_STATUS(kr_query(idx, "rust c abi", vec, DIM, TOP_K, 0, hits, TOP_K, &n),
                 "kr_query");
    REQUIRE(n > 0);
    REQUIRE(n <= (uint32_t)TOP_K);

    /* A too-small caller buffer must report the required size and leave the
       output untouched. */
    needed = 0;
    REQUIRE(kr_query(idx, "rust c abi", vec, DIM, TOP_K, 0, hits, 1, &needed) ==
            KR_ERR_BUFFER_TOO_SMALL);
    REQUIRE(needed > 1);

    /* The optional dense rank of a lexical hit is the documented sentinel. */
    needed = 0;
    CHECK_STATUS(kr_query(idx, "rust c abi", NULL, 0, TOP_K, 1, hits, TOP_K, &needed),
                 "kr_query (lexical)");
    REQUIRE(needed > 0);
    REQUIRE(hits[0].lexical_rank != KR_RANK_NONE);
    REQUIRE(hits[0].dense_rank == KR_RANK_NONE);

    /* The trace dump reports its required size and then returns the payload. */
    trace_len = 0;
    REQUIRE(kr_trace_dump(idx, NULL, 0, &trace_len) == KR_ERR_BUFFER_TOO_SMALL);
    REQUIRE(trace_len > 0);
    trace = (char *)malloc((size_t)trace_len);
    REQUIRE(trace != NULL);
    CHECK_STATUS(kr_trace_dump(idx, trace, trace_len, &trace_len), "kr_trace_dump");
    REQUIRE(strstr(trace, "events") != NULL);
    free(trace);
    trace = NULL;

    CHECK_STATUS(kr_delete(idx, DELETE_ID), "kr_delete");
    CHECK_STATUS(kr_flush(idx), "kr_flush");
    CHECK_STATUS(kr_stats(idx, &stats), "kr_stats");
    REQUIRE(stats.num_live == (uint64_t)DOC_COUNT - 1);

    CHECK_STATUS(kr_close(idx), "kr_close");
    idx = NULL;

    CHECK_STATUS(kr_open(dir, DIM, 1, &reopened), "kr_open (reopen)");
    REQUIRE(reopened != NULL);
    CHECK_STATUS(kr_stats(reopened, &stats), "kr_stats (reopen)");
    REQUIRE(stats.num_live == (uint64_t)DOC_COUNT - 1);

    n = 0;
    CHECK_STATUS(kr_query(reopened, "rust c abi", vec, DIM, TOP_K, 0, hits, TOP_K, &n),
                 "kr_query (reopen)");
    REQUIRE(n > 0);

    CHECK_STATUS(kr_refresh(reopened), "kr_refresh");
    CHECK_STATUS(kr_close(reopened), "kr_close (reopen)");
    reopened = NULL;

    CHECK_STATUS(kr_verify_index(dir, &stats), "kr_verify_index");
    REQUIRE(stats.num_live == (uint64_t)DOC_COUNT - 1);

    printf("c_smoke ok: %d documents added, %" PRIu32 " hits returned, verify num_live=%" PRIu64 "\n",
           DOC_COUNT, n, stats.num_live);
    return 0;
}
