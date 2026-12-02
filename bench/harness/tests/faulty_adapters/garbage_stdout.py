#!/usr/bin/env python3
"""故障适配器：向 stdout 输出非 JSON 垃圾文本。"""
import json
import sys

for line in sys.stdin:
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "hello":
        print(json.dumps({"ok": True, "name": "faulty-garbage", "version": "0.1", "mode": "in_process", "test_only": True}), flush=True)
    elif cmd == "load_corpus":
        print("NOT_VALID_JSON_ON_STDOUT", flush=True)
