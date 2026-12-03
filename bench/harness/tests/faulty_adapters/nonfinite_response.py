#!/usr/bin/env python3
"""Faulty adapter returning NaN in load_corpus seconds."""
import sys
import json

for line in sys.stdin:
    req = json.loads(line)
    cmd = req.get("cmd")
    rid = req.get("id")
    if cmd == "hello":
        print(json.dumps({"ok": True, "id": rid, "protocol": "kr-adapter/1", "name": "faulty-nan", "version": "0.1", "mode": "in_process", "test_only": True, "language": "Python", "notes": ""}), flush=True)
    elif cmd == "load_corpus":
        print(f'{{"ok":true,"id":{rid},"docs":200,"seconds":NaN}}', flush=True)
    elif cmd == "shutdown":
        print(json.dumps({"ok": True, "id": rid}), flush=True)
        sys.exit(0)
    else:
        print(json.dumps({"ok": False, "id": rid, "error": f"unexpected cmd {cmd}"}), flush=True)
