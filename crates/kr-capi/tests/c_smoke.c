#include "keyrag.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc >= 2);
    const char *dir = argv[1];

    uint32_t maj = 0, min = 0, pat = 0;
    kr_version(&maj, &min, &pat);
    assert(maj == KR_ABI_VERSION_MAJOR);
    assert(min == KR_ABI_VERSION_MINOR);
    assert(pat == KR_ABI_VERSION_PATCH);

    KrIndex *idx = NULL;
    assert(kr_open(dir, 4, 1, &idx) == KR_OK);
    assert(idx != NULL);

    float v1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v2[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    assert(kr_add(idx, "doc1", "Title One", "rust c abi integration", v1, 4) == KR_OK);
    assert(kr_add(idx, "doc2", NULL, "unrelated text", v2, 4) == KR_OK);
    assert(kr_flush(idx) == KR_OK);

    KrStats st;
    assert(kr_stats(idx, &st) == KR_OK);
    assert(st.num_live == 2);

    KrHit hits[8];
    uint32_t n = 0;
    assert(kr_query(idx, "integration", v1, 4, 5, 0, hits, 8, &n) == KR_OK);
    assert(n >= 1);
    assert(strcmp(hits[0].external_id, "doc1") == 0);

    assert(kr_delete(idx, "doc2") == KR_OK);
    assert(kr_flush(idx) == KR_OK);
    assert(kr_stats(idx, &st) == KR_OK);
    assert(st.num_live == 1);

    char trace[256];
    uint32_t tlen = 0;
    assert(kr_trace_dump(trace, sizeof(trace), &tlen) == KR_OK);
    assert(tlen > 0);

    kr_close(idx);
    assert(kr_verify_index(dir, &st) == KR_OK);
    assert(st.num_live == 1);
    return 0;
}
