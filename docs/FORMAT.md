# Segment Format Guide (`KRSEG` v1)

For the byte-exact specification, see [specs/segment-format.md](../specs/segment-format.md).

## Layout Summary

```text
[ Header (128 B) ] -> [ Section Table (48 B * N) ] -> [ 64B-aligned Sections ] -> [ Footer (32 B) ]
```

- Little-endian throughout, 64-byte aligned section payloads, zero-padded gaps, CRC32C (Castagnoli) checksums on header, each section, whole-file body, and footer.
- Sections are written in strictly ascending type order (`1..=14`; `32..=39` reserved for D-006 ANN structures).

## Inspecting a Segment

- Rust API (`crates/kr-format`):
  - `Segment::open(path)` (mmap-backed, O(1) open) or `Segment::from_bytes(&bytes)`
  - `seg.header()`, `seg.sections()`, `seg.verify_full()`
  - Typed accessors: `doc_id(i)`, `text(i)`, `title(i)`, `doc_len(i)`, `vec_i8_header()`, `vec_i8_row(i)`, `vec_bin_row(i)`, `tombstones()`, `perms_group(gid)`, `perms_public()`, `column_value(name, i)`, `seg_meta()`, `vec_f32_row(i)`, and `raw_section(sec_type)`.
