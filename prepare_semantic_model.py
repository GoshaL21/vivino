"""Download a public, revision-pinned MiniLM ONNX encoder for local experiments."""

import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/minilm"))
    parser.add_argument("--revision", help="Pin a known commit; default resolves and records current commit")
    args = parser.parse_args()
    repo = "sentence-transformers/all-MiniLM-L6-v2"
    revision = args.revision or HfApi(token=False).model_info(repo).sha
    args.output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for filename in ("tokenizer.json", "onnx/model_quint8_avx2.onnx"):
        path = hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                               local_dir=args.output_dir, token=False)
        hashes[filename] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        print(f"Downloaded {filename}", flush=True)
    manifest = {"model_id": repo, "revision": revision, "sha256": hashes,
                "max_tokens": 256, "pooling": "attention-mask mean + L2 normalization",
                "backend": "ONNX CPU, uint8 AVX2"}
    (args.output_dir / "encoder.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
