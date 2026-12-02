#!/usr/bin/env bash
# 基于纯 bash/sed/awk 的 kr-adapter/1 最小一致性示例适配器。
set -euo pipefail

FIRST_DOC=""
DOC_COUNT=0

# 从单行 JSON 提取指定字符串或整数字段（支持任意空白）
json_str() {
    printf '%s' "$1" | sed -n "s/.*\"$2\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p"
}

json_int() {
    printf '%s' "$1" | sed -n "s/.*\"$2\"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p"
}

# 将 uint64 纳秒值按小端 8 字节写入指定文件
write_u64le() {
    local val="$1"
    local out_file="$2"
    local hex
    hex="$(printf '%016x' "$val")"
    printf "\\x${hex:14:2}\\x${hex:12:2}\\x${hex:10:2}\\x${hex:8:2}\\x${hex:6:2}\\x${hex:4:2}\\x${hex:2:2}\\x${hex:0:2}" >> "$out_file"
}

while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    cmd="$(json_str "$line" "cmd")"
    rid="$(json_int "$line" "id")"

    case "$cmd" in
        hello)
            printf '{"ok":true,"id":%s,"protocol":"kr-adapter/1","name":"example-shell","version":"0.1.0","mode":"in_process","test_only":true,"language":"bash+awk","notes":"conformance example"}\n' "$rid"
            ;;
        load_corpus)
            cpath="$(json_str "$line" "path")"
            DOC_COUNT="$(awk 'NF{c++} END{print c+0}' "$cpath")"
            FIRST_DOC="$(awk 'NF{print; exit}' "$cpath" | sed -n 's/.*"_id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')"
            printf '{"ok":true,"id":%s,"docs":%s,"seconds":0.001}\n' "$rid" "$DOC_COUNT"
            ;;
        build)
            printf '{"ok":true,"id":%s,"seconds":0.001,"index_bytes":0}\n' "$rid"
            ;;
        query_batch)
            qpath="$(json_str "$line" "queries_path")"
            passes="$(json_int "$line" "timed_passes")"
            out_dir="$(json_str "$line" "out_dir")"
            mkdir -p "$out_dir"
            trec_file="$out_dir/run.trec"
            lat_file="$out_dir/latencies.u64le"
            : > "$trec_file"
            : > "$lat_file"

            qids="$(awk 'NF{print}' "$qpath" | sed -n 's/.*"_id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')"
            qcount=0
            for _ in $qids; do qcount=$((qcount + 1)); done

            for ((p=1; p<=passes; p++)); do
                for qid in $qids; do
                    t0="$(date +%s%N)"
                    # 固定返回首篇文档的确定性排序
                    if (( p == passes )) && [[ -n "$FIRST_DOC" ]]; then
                        printf '%s Q0 %s 1 1.000000 example-shell\n' "$qid" "$FIRST_DOC" >> "$trec_file"
                    fi
                    t1="$(date +%s%N)"
                    dt=$((t1 - t0))
                    if (( dt <= 0 )); then dt=1; fi
                    write_u64le "$dt" "$lat_file"
                done
            done
            printf '{"ok":true,"id":%s,"queries":%s,"passes":%s,"rank_stable":true}\n' "$rid" "$qcount" "$passes"
            ;;
        shutdown)
            printf '{"ok":true,"id":%s}\n' "$rid"
            exit 0
            ;;
        *)
            printf '{"ok":false,"id":%s,"error":"unknown command"}\n' "$rid"
            ;;
    esac
done
