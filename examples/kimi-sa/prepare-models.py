# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check cached SA checkpoint files and stage an isolated tokenizer correction."""

import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen


def read_url(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def file_hash(path, git_blob=False):
    digest = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model(root, repo, revision, output, draft=False):
    manifest = json.loads(read_url(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"))
    (output / ("draft-manifest.json" if draft else "main-manifest.json")).write_text(json.dumps(manifest))
    shard_count = 0
    for entry in manifest["siblings"]:
        name = entry["rfilename"]
        if name in (".gitattributes", "LICENSE", "README.md") or name.startswith("assets/"):
            continue
        path = root / name
        if name == "encoding_k3.py":
            path = output / name
            path.write_bytes(read_url(f"https://huggingface.co/{repo}/resolve/{revision}/{name}"))
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise SystemExit(f"Missing file or size mismatch: {path}")
        if name.endswith(".safetensors"):
            shard_count += 1
            if not draft:
                continue
        expected = entry.get("lfs", {}).get("sha256") or entry["blobId"]
        actual = file_hash(path, git_blob="lfs" not in entry)
        if actual != expected:
            raise SystemExit(f"Checkpoint hash mismatch: {path}")
    print(f"{repo}@{revision}: {shard_count} shards present; "
          f"{'all runtime files hashed' if draft else 'runtime metadata hashed; main weights checked by size only'}", flush=True)


if __name__ == "__main__":
    model_root, output = map(Path, sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    verify_model(model_root / "moonshotai/Kimi-K3.1-Pro", "moonshotai/Kimi-K3.1-Pro",
                 "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e", output)
    verify_model(model_root / "Inferact/Kimi-K3.1-Pro-DSpark-e4e6e626", "Inferact/Kimi-K3.1-Pro-DSpark",
                 "e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f", output, draft=True)
