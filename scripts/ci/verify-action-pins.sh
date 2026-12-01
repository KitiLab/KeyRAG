#!/usr/bin/env bash
# 验证 .github/workflows 中所有 uses: 固定 SHA 与其注释声明的 tag 提交 SHA 一致。
set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT_DIR"

python3 - <<'PY'
import glob
import json
import re
import subprocess
import sys

workflows = sorted(glob.glob(".github/workflows/*.yml") + glob.glob(".github/workflows/*.yaml"))
uses_re = re.compile(r"^\s*(?:-\s*)?uses:\s*([^@\s]+)@([0-9a-f]{40})\s+#\s*(\S+)")

checked = 0
for wf in workflows:
    with open(wf, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            m = uses_re.match(line)
            if not m:
                continue
            repo, pinned_sha, tag = m.group(1), m.group(2), m.group(3)
            ref_raw = subprocess.check_output(
                ["gh", "api", f"repos/{repo}/git/ref/tags/{tag}"],
                text=True,
            )
            ref_obj = json.loads(ref_raw)["object"]
            if ref_obj["type"] == "tag":
                tag_raw = subprocess.check_output(
                    ["gh", "api", f"repos/{repo}/git/tags/{ref_obj['sha']}"],
                    text=True,
                )
                resolved_sha = json.loads(tag_raw)["object"]["sha"]
            else:
                resolved_sha = ref_obj["sha"]

            if resolved_sha != pinned_sha:
                print(
                    f"FAIL  {wf}:{lineno}: {repo}@{pinned_sha} does not match tag {tag} ({resolved_sha})",
                    file=sys.stderr,
                )
                sys.exit(1)
            print(f"PASS  {wf}:{lineno}: {repo} {tag} -> {resolved_sha}")
            checked += 1

if checked == 0:
    print("FAIL  no uses: pins found to verify", file=sys.stderr)
    sys.exit(1)
PY
