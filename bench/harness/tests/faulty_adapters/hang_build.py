#!/usr/bin/env python3
"""故障适配器：在 build 阶段休眠超时。"""
import json
import sys
import time

for line in sys.stdin:
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "hello":
        print(json.dumps({"ok": True, "name": "faulty-hang", "version": "0.1", "mode": "in_process", "test_only": True}), flush=True)
    elif cmd == "load_corpus":
        print(json.dumps({"ok": True, "docs": 1, "seconds": 0.0}), flush=True)
    elif cmd == "build":
        time.sleep(30)
