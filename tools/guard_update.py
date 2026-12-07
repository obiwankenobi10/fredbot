"""Rebuild the CompanionGuard golden manifest (run by a HUMAN session, never the agent).

Copies every [PROTECTED] file to ~/CompanionGuard/golden/ and writes
manifest.json with their SHA-256 hashes. healthcheck.py restores from these copies
whenever a protected file on disk stops matching.

Run after every LEGITIMATE change to a protected file:
    .venv\\Scripts\\python.exe tools\\guard_update.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.common import paths  # noqa: E402


def main() -> int:
    paths.GUARD_GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}
    for f in paths.PROTECTED_FILES:
        if not f.is_file():
            print(f"SKIP (missing): {f}")
            continue
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        shutil.copy2(f, paths.GUARD_GOLDEN_DIR / f.name)
        manifest[str(f)] = digest
        print(f"golden: {f.name}  {digest[:16]}…")
    paths.GUARD_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest written: {paths.GUARD_MANIFEST}  ({len(manifest)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
