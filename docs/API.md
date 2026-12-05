# API

KeyRAG exposes three surfaces: a stable C ABI, a thin safe Rust facade, and a
command line interface. This document is the reference for all three.

The requirements implemented here are SPEC **KR-A01** (stable C ABI with
opaque handles and an error code enum), **KR-A02** (caller-owned buffers,
thread-safe queries), **KR-A03** (semantic versioning of the ABI with a
header checked in CI), **KR-A04** (a thin safe Rust crate and a CLI) and
**KR-A05** (no MCP, no network server, no wrapper layer inside this
repository).

## 1. The C ABI

The normative header is
[crates/kr-capi/include/keyrag.h](../crates/kr-capi/include/keyrag.h). It is
written by hand; the implementation lives in
[crates/kr-capi/src/lib.rs](../crates/kr-capi/src/lib.rs).

### 1.1 Rules that hold for every function

| Rule | Detail |
| :--- | :--- |
| No unwinding | Every entry point runs its body inside \`catch_unwind\`. A panic becomes \`KR_ERR_INTERNAL\`; nothing crosses the boundary. |
| Pointer validation | Every pointer is checked for null before it is dereferenced. |
| Length validation | Vector lengths are checked against the pointer they describe. A null vector with a non-zero length is rejected. |
| Caller-owned buffers | Every output is written into memory the caller owns. No function allocates memory the caller must free. |
| Too-small buffers | When the buffer cannot hold the result, the required size is written to the length out-parameter, the buffer is left untouched and \`KR_ERR_BUFFER_TOO_SMALL\` is returned. |
| Thread-safe queries | A query only reads an immutable index snapshot, so several threads may call \`kr_query\` on the same handle at the same time. |
| Opaque handles | \`KrIndex\` is opaque. Its layout never appears in the header. |

### 1.2 Versioning

The ABI carries a semantic version triple, mirrored in the header and in Rust:

```c
#define KR_ABI_VERSION_MAJOR 0
#define KR_ABI_VERSION_MINOR 3
#define KR_ABI_VERSION_PATCH 0
```

The major version is bumped on an incompatible change, the minor version when
functions are added, the patch version for backwards-compatible fixes.
\`scripts/ci/check-abi.sh\` compares the header with the Rust declarations and
fails when the header changed without a version bump
(KR-A03).

### 1.3 Status codes

| Code | Name | Meaning |
| ---: | :--- | :--- |
| 0 | \`KR_OK\` | The call succeeded. |
| 1 | \`KR_ERR_NULL\` | A required pointer was null. |
| 2 | \`KR_ERR_INVALID_ARG\` | An argument was out of range or malformed. |
| 3 | \`KR_ERR_IO\` | An I/O error occurred. |
| 4 | \`KR_ERR_CORRUPT\` | The index on disk is corrupt. |
| 5 | \`KR_ERR_NOT_FOUND\` | The requested object does not exist. |
| 6 | \`KR_ERR_BUFFER_TOO_SMALL\` | The buffer is too small; the required size was written out. |
| 7 | \`KR_ERR_LOCKED\` | The index directory is locked by another writer. |
| 8 | \`KR_ERR_PRINCIPAL_REQUIRED\` | The index is restricted and the query carried no principal. |
| 255 | \`KR_ERR_INTERNAL\` | An internal error occurred, including a caught panic. |

\`kr_error_string\` turns a code into a static, NUL-terminated message. The
string must not be freed by the caller.

### 1.4 Functions

| Function | Purpose |
| :--- | :--- |
| \`kr_open(dir, dimension, access_mode, out_handle)\` | Opens or creates an index directory and writes the handle to \`out_handle\`. A zero \`access_mode\` makes a newly created index restricted (every query needs a principal); a non-zero one makes it open. An existing index keeps the mode stored in its manifest. |
| \`kr_close(handle)\` | Releases a handle. The handle must not be used afterwards. Closing the same handle twice is undefined behaviour (a double free); callers must set their pointer to \`NULL\` after the first close. |
| \`kr_add(handle, external_id, title, text, vector, vector_len, groups, group_count)\` | Adds or replaces a document. A null \`title\` means "no title"; a null vector with a zero length means "no embedding". \`groups\` is null or an array of group ids; a document with no groups is public. A grouped document is rejected on an open index. The mutation is visible to \`kr_query\` only after \`kr_refresh\` or \`kr_flush\` (snapshot isolation, KR-L04). |
| \`kr_delete(handle, external_id)\` | Deletes a document by external id. The deletion is visible to \`kr_query\` only after \`kr_refresh\` or \`kr_flush\`. |
| \`kr_refresh(handle)\` | Rebuilds the in-memory buffer segment and republishes the reader snapshot without writing to disk. Mutations are visible to queries only after \`kr_refresh\` or \`kr_flush\`. |
| \`kr_flush(handle)\` | Commits the write buffer to a new segment and commits it to disk. |
| \`kr_query(handle, text, vector, vector_len, k, mode, principal, principal_count, out_hits, out_cap, out_len)\` | Runs a query. \`mode\` is 0 for hybrid, 1 for lexical and 2 for dense. \`k\` must be between 1 and 100. \`principal\` is null (no principal) or an array of group ids; a non-null pointer with a zero count is the empty principal, which sees only public chunks. A restricted index without a principal returns \`KR_ERR_PRINCIPAL_REQUIRED\`. |
| \`kr_stats(handle, out_stats)\` | Writes the counters of an index into a caller-owned struct. |
| \`kr_trace_dump(handle, out_buf, out_cap, out_len)\` | Writes the trace of the most recent query as a NUL-terminated JSON document. |
| \`kr_version(major, minor, patch)\` | Writes the ABI version triple. All three pointers must be non-null. |
| \`kr_verify_index(dir, out_stats)\` | Verifies an index directory and reports its counters. A null \`out_stats\` verifies without reporting. |
| \`kr_error_string(status)\` | Returns the message of a status code. |

### 1.4.1 Snapshot isolation

\`kr_add\`, \`kr_delete\` and a replace all append to the WAL and the in-memory
buffer, but \`kr_query\` keeps reading the last published snapshot until
\`kr_refresh\` or \`kr_flush\` is called (KR-L04). A caller that wants
read-your-writes must refresh. \`keyrag add\` and \`keyrag delete\` always call
\`kr_flush\`, so the CLI does not have this gap.

### 1.4.2 Verification

\`kr_open\` verifies the segment header and the section table. It does not check
the CRC of every section payload; SPEC KR-F03 allows that on-demand check.
\`kr_verify_index\` verifies the whole directory, including every section CRC.
A reader that opens a copied or otherwise untrusted index should call
\`kr_verify_index\` first, or use \`keyrag query --verify\` on the CLI. The
\`keyrag verify\` subcommand always checks every section.

### 1.5 Result rows

```c
typedef struct KrHit {
    char external_id[256];
    float score;
    uint32_t lexical_rank;
    uint32_t dense_rank;
    uint32_t local_id;
} KrHit;
```

- \`external_id\` is NUL-terminated and truncated at a character boundary, so
  the C side never sees a split UTF-8 sequence.
- \`lexical_rank\` and \`dense_rank\` are **optional**. When the retriever that
  would fill a rank produced no candidate for that hit, the field holds the
  sentinel \`KR_RANK_NONE\` (\`0xFFFFFFFF\`). The engine uses \`0\` internally;
  the ABI remaps it, because the C side must be able to tell "rank 0" from
  "no rank" without reading the query mode.

### 1.6 Example

```c
#include "keyrag.h"
#include <stdio.h>

int main(void) {
    KrIndex *idx = NULL;
    if (kr_open("index", 384, 1, &idx) != KR_OK) {
        return 1;
    }
    float vector[384] = {0};
    kr_add(idx, "doc-1", "Title", "text of the document", vector, 384, NULL, 0);

    /* Mutations are visible to queries only after refresh or flush. */
    if (kr_refresh(idx) != KR_OK) {
        kr_close(idx);
        return 1;
    }

    KrHit hits[10];
    uint32_t n = 0;
    if (kr_query(idx, "text", vector, 384, 10, 0, NULL, 0, hits, 10, &n) == KR_OK) {
        for (uint32_t i = 0; i < n; i++) {
            printf("%u\t%s\n", i + 1, hits[i].external_id);
        }
    }
    kr_close(idx);
    idx = NULL;
    return 0;
}
```

Compile it against the static library:

```bash
cargo build --release -p kr-capi
cc -std=c11 -pedantic -Wall -Wextra -Werror -I crates/kr-capi/include \
   example.c target/release/libkr_capi.a -lpthread -ldl -lm -o example
```

### 1.7 Differences from the names in SPEC KR-A01

SPEC KR-A01 names the functions \`kr_ingest\`, \`kr_verify\` and
\`kr_aggregate\`. The ABI implements the names of the work package brief
instead, which are a superset of the lifecycle verbs:

| SPEC KR-A01 | This ABI |
| :--- | :--- |
| \`kr_ingest\` | \`kr_add\` (plus \`kr_delete\`) |
| \`kr_verify\` | \`kr_verify_index\` |
| \`kr_aggregate\` | Not implemented: aggregation is a Phase 2 feature and an explicit non-goal of this phase. |

The amendment of SPEC KR-A01 belongs to W3d, which is the milestone that
updates SPEC.md.

## 2. The safe Rust facade

[crates/keyrag](../crates/keyrag) is the supported Rust entry point. It
re-exports the engine API and nothing else.

```rust
use keyrag::{AddDoc, IndexHandle, LifecycleConfig};
use std::path::Path;

let index = IndexHandle::open_or_create(Path::new("index"), LifecycleConfig::default())?;
index.add(AddDoc {
    external_id: "doc-1".to_string(),
    title: None,
    text: "text of the document".to_string(),
    vector: None,
    group_ids: Vec::new(),
    is_public: true,
    columns: Vec::new(),
})?;
```

Guarantees:

- \`#![forbid(unsafe_code)]\`: the crate holds no unsafe code at all.
- No third-party dependencies. The only dependencies are the in-tree
  \`kr-engine\` and \`kr-format\` crates, which it re-exports.
- The re-exported types are the engine types themselves, not wrappers.

## 3. The command line interface

The binary is \`keyrag\`, built from
[crates/kr-cli](../crates/kr-cli).

| Subcommand | Purpose |
| :--- | :--- |
| \`index\` | Build an index from a JSONL corpus. |
| \`query\` | Run a query and print the ranked hits. |
| \`add\` | Add one document and commit it. |
| \`delete\` | Delete one document and commit it. |
| \`refresh\` | Rebuild the in-memory snapshot without writing to disk. |
| \`flush\` | Commit the write buffer to a new segment. |
| \`inspect\` | Report the segments, the size of every section, the term count and the vector count. |
| \`verify\` | Verify an index directory and report its counters. |
| \`trace\` | Run a query and print the trace of its stages. |
| \`adapter\` | Speak the \`kr-adapter/1\` benchmark protocol on stdin and stdout. |

### 3.1 Corpus format

Each line of the corpus is a JSON object:

| Field | Meaning |
| :--- | :--- |
| \`id\` | The document id. Required. \`_id\` is accepted as an alias. |
| \`title\` | Optional title. |
| \`text\` | The document text. \`content\` is accepted as an alias. |
| \`embedding\` | Optional vector, as an array of numbers. \`vector\` is accepted as an alias. |
| \`groups\` | Optional array of group ids. A record without groups is public; a grouped record makes the index restricted. |

Duplicate ids are rejected.

### 3.2 Options

| Command | Options |
| :--- | :--- |
| \`index\` | \`--out DIR\`, \`--vectors CACHE_DIR\`, \`--static-model FILE.krm\`, \`--groups IDS\`, \`--restricted\`, \`--dim N\` |
| \`query\` | \`--index DIR\`, \`--vector-file FILE\`, \`--k N\`, \`--principal IDS\`, \`--mode MODE\`, \`--verify\`, \`--json\` |
| \`add\` | \`--index DIR\`, \`--id ID\`, \`--title TITLE\`, \`--text TEXT\`, \`--vector-file FILE\`, \`--groups IDS\` |
| \`delete\` | \`--index DIR\`, \`--id ID\` |
| \`refresh\`, \`flush\`, \`inspect\`, \`verify\`, \`trace\` | \`--index DIR\`; \`inspect\` and \`query\` also take \`--json\` |

- \`--vectors\` reads the vectors of the corpus from an embedding cache
  directory, matched by document id.
- \`--static-model\` embeds the text of every document with a static model.
  The two options are mutually exclusive.
- \`--groups\` is a comma separated list of group ids. Records without their own
  \`groups\` array inherit it. A record may carry \`"groups": [1, 2]\` instead.
- Creating an index with \`--restricted\`, or with any grouped document, stores
  the restricted access mode in the manifest. Adding a grouped document to an
  open index is rejected.
- \`--principal\` is a comma separated list of group ids. A query that carries
  one always filters: it sees public chunks plus chunks sharing at least one
  group, and an empty principal sees only public chunks. A query without a
  principal is refused on a restricted index.
- \`--verify\` runs the full section-CRC verification before querying. Without
  it a query verifies only the header and the segment table, which KR-F03
  permits; the \`verify\` subcommand checks every section.
- \`--vector-file\` holds a query vector, either as a JSON array of numbers or
  as a raw little-endian \`f32\` vector.
- \`--mode\` is \`hybrid\`, \`lexical\` or \`dense\`. A dense query needs a
  \`--vector-file\`.

### 3.3 Exit codes

| Code | Meaning |
| ---: | :--- |
| 0 | Success. |
| 1 | A usage or runtime error: an unknown subcommand, a missing option, a missing index directory, an I/O failure. |
| 2 | A data error: a malformed corpus, a duplicate document id, a corrupt index. |

### 3.4 The trace

\`trace\` runs a query and prints the stages of its trace ring as JSON. The
stages are \`query_start\`, \`allowed_set\`, \`analyze\`, \`lexical\`,
\`dense\`, \`fusion\` and \`pack\` (SPEC KR-O01, KR-O02, KR-O03).

## 4. The JSON module

[crates/kr-ingest](../crates/kr-ingest) holds the in-tree RFC 8259 parser
and writer. It is strict: no comments, no trailing commas, no unquoted keys,
no leading plus, no leading zeroes. Nesting is limited to 64 levels and
inputs are limited by an explicit size parameter. Parse errors carry the byte
offset at which they were detected.
