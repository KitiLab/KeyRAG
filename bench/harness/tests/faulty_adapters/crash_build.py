#!/usr/bin/env python3
"""故障适配器：在 build 阶段直接非零退出。"""
import json
import sys

for line in sys.stdin:
    req = json.loads(line)
    cmd = req.get("cmd")
    rid = req.get("id")
    if cmd == "hello":
        print(json.dumps({"ok": True, "id": rid, "protocol": "kr-adapter/1", "name": "faulty-crash", "version": "0.1", "mode": "in_process", "test_only": True, "language": "Python", "notes": ""}), flush=True)
    elif cmd == "load_corpus":
        print(json.dumps({"ok": True, "id": rid, "docs": 200, "seconds": 0.0}), flush=True)
    elif cmd == "build":
        sys.stderr.write("simulated crash in build\n")
        sys.exit(42)
