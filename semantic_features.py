"""Frozen MiniLM sentence embeddings via CPU ONNX, without a PyTorch dependency."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from clean_reviews import normalize_review_text


def text_key(text):
    return hashlib.sha256(normalize_review_text(text)[0].encode()).hexdigest()


class FrozenSentenceEncoder(TransformerMixin, BaseEstimator):
    def __init__(self, model_dir, cache_dir=None, threads=4, batch_size=64):
        self.model_dir, self.cache_dir = model_dir, cache_dir
        self.threads, self.batch_size = threads, batch_size

    def fit(self, texts, y=None):
        self.fitted_ = True
        return self

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in (
            "_runtime_", "_tokenizer_", "_cache_vectors_", "_cache_map_", "_cache_checked_",
        )}

    def _load_runtime(self):
        if hasattr(self, "_runtime_"):
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer
        directory = Path(self.model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        self._runtime_ = ort.InferenceSession(str(directory / "onnx/model_quint8_avx2.onnx"), options,
                                             providers=["CPUExecutionProvider"])
        self._tokenizer_ = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer_.enable_truncation(max_length=256)
        self._tokenizer_.enable_padding(pad_id=0, pad_token="[PAD]")

    @staticmethod
    def pool(token_vectors, attention_mask):
        mask = np.asarray(attention_mask, dtype=np.float32)[..., None]
        pooled = (token_vectors * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)

    def _encode(self, texts):
        self._load_runtime()
        texts = [normalize_review_text(t)[0] for t in texts]
        # Similar lengths in a batch reduce padding and CPU work.
        order = np.argsort([len(t) for t in texts], kind="stable")
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        input_names = {i.name for i in self._runtime_.get_inputs()}
        for start in range(0, len(order), self.batch_size):
            indices = order[start:start + self.batch_size]
            encoded = self._tokenizer_.encode_batch([texts[i] for i in indices])
            inputs = {
                "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64),
                "token_type_ids": np.asarray([e.type_ids for e in encoded], dtype=np.int64),
            }
            output = self._runtime_.run(None, {k: v for k, v in inputs.items() if k in input_names})[0]
            vectors[indices] = self.pool(output, inputs["attention_mask"])
            if len(texts) > 1000 and (start % 2048 == 0 or start + self.batch_size >= len(order)):
                print(f"Embedded {min(start + self.batch_size, len(order)):,}/{len(order):,} reviews.", flush=True)
        return vectors

    def transform(self, texts):
        texts = list(texts)
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        if self.cache_dir and not hasattr(self, "_cache_checked_"):
            directory = Path(self.cache_dir)
            if (directory / "keys.json").exists():
                descriptor = json.loads((directory / "keys.json").read_text())
                manifest = json.loads((Path(self.model_dir) / "encoder.json").read_text())
                if descriptor["encoder"] != manifest:
                    raise ValueError("Embedding cache was generated with a different encoder")
                self._cache_map_ = {key: i for i, key in enumerate(descriptor["keys"])}
                self._cache_vectors_ = np.load(directory / "vectors.npy", mmap_mode="r")
            self._cache_checked_ = True
        if hasattr(self, "_cache_map_"):
            keys = [text_key(t) for t in texts]
            result = np.empty((len(texts), 384), dtype=np.float32)
            missing = []
            for i, key in enumerate(keys):
                if key in self._cache_map_:
                    result[i] = self._cache_vectors_[self._cache_map_[key]]
                else:
                    missing.append(i)
            if missing:
                result[missing] = self._encode([texts[i] for i in missing])
            return result
        return self._encode(texts)


def prepare_embedding_cache(texts, model_dir, cache_dir, threads=4):
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(model_dir) / "encoder.json").read_text())
    keys = [text_key(t) for t in texts]
    descriptor = {"encoder": manifest, "keys": keys}
    if (directory / "keys.json").exists() and (directory / "vectors.npy").exists():
        if json.loads((directory / "keys.json").read_text()) == descriptor:
            return
    encoder = FrozenSentenceEncoder(str(Path(model_dir).resolve()), threads=threads)
    vectors = encoder.transform(texts)
    np.save(directory / "vectors.npy", vectors)
    (directory / "keys.json").write_text(json.dumps(descriptor))
