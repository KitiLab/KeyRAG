# Quickstart

From a folder of JSONL files to a first query in five commands.

## 0. The input

KeyRAG reads a corpus as [JSONL](https://jsonlines.org): one JSON object per
line, UTF-8, LF line endings. Every record needs an id; text, title and an
embedding are optional.

```json
{"id": "doc-1", "title": "KeyRAG", "text": "KeyRAG is an embedded retrieval engine."}
{"id": "doc-2", "title": "Rust", "text": "Rust is a systems programming language."}
{"id": "doc-3", "text": "Retrieval augmented generation keeps the corpus in the index."}
```

Put the corpus in a folder:

```bash
mkdir -p corpus
cat > corpus/docs.jsonl <<'EOF'
{"id": "doc-1", "title": "KeyRAG", "text": "KeyRAG is an embedded retrieval engine."}
{"id": "doc-2", "title": "Rust", "text": "Rust is a systems programming language."}
{"id": "doc-3", "text": "Retrieval augmented generation keeps the corpus in the index."}
EOF
```

## 1. Build the CLI

```bash
cargo build --release -p kr-cli
export PATH="$PWD/target/release:$PATH"
```

## 2. Index the corpus

```bash
keyrag index corpus/docs.jsonl --out index
```

The output names the number of indexed documents, the generation counter and
the number of live documents:

```
indexed 3 documents into index (generation 1, 3 live)
```

## 3. Query the index

```bash
keyrag query "systems programming language" --index index --k 3
```

```
2 hits (k=3, mode=hybrid)
1	0.016393442	doc-2
2	0.016129032	doc-1
```

Add --json for machine readable output:

```bash
keyrag query "systems programming language" --index index --k 3 --json
```

```json
{"k":3,"mode":"hybrid","hits":[{"rank":1,"score":0.016393441706895828,"id":"doc-2","lexical_rank":1,"dense_rank":null}]}
```

## 4. Inspect the index

```bash
keyrag inspect --index index
```

The report lists the segments of the index, the size and the element count of
every section, the number of distinct terms and the number of vectors:

```
index: index
generation: 1
live documents: 3
total chunks: 3
segments: 1
  seg-0000000000000001.krseg  chunks=3 bytes=1165 terms=14
    doc_ids      bytes=47           count=3
    texts        bytes=121          count=3
    ...
terms: 14
vectors: 0
dimension: 0
```

## 5. Verify the index

```bash
keyrag verify --index index
```

```
verified index (generation 1, 1 segments, 3 chunks, 3 live documents)
```

## Next steps

- [docs/API.md](API.md) documents the C ABI, the safe Rust facade and every
  CLI subcommand.
- [docs/ENGINE.md](ENGINE.md) describes the engine inside the index.
- [docs/FORMAT.md](FORMAT.md) describes the on-disk format.
- The C ABI lives in [crates/kr-capi/include/keyrag.h](../crates/kr-capi/include/keyrag.h).
