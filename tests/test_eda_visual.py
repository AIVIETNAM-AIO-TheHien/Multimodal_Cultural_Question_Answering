import hashlib
from contextlib import closing

import joblib
import numpy as np
import pytest

from src.eda import clustering, embeddings


def test_embedding_cache_resumes_and_rejects_an_incomplete_manifest(tmp_path):
    cache = tmp_path / "embeddings" / "clip.sqlite3"
    signature, image_hash = "a" * 64, "b" * 64
    vector = np.eye(1, embeddings.EMBEDDING_DIM, dtype="<f4")[0]
    key = (signature, image_hash)
    for _ in range(2):
        with closing(embeddings._open_cache(cache)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)", (*key, vector.tobytes()))
    manifest = cache.with_name("train_manifest.json")
    payload = {
        "mode": "full", "status": "complete", "split": "train", "model_signature": signature,
        "rows": [{"status": "ok", "sha256": image_hash, "is_unique_representative": True}],
    }
    embeddings._write_json_atomic(manifest, payload)
    rows, vectors = embeddings.load_split(tmp_path, "train")
    assert len(rows) == 1
    np.testing.assert_array_equal(vectors, vector[None])
    with closing(embeddings._open_cache(cache, read_only=True)) as conn:
        assert conn.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 1
    embeddings._write_json_atomic(manifest, {**payload, "status": "incomplete"})
    with pytest.raises(ValueError, match="Incomplete"):
        embeddings.load_split(tmp_path, "train")


def test_clustering_fits_only_train_vectors(tmp_path, monkeypatch):
    sizes = {"train": 40, "dev": 9, "devtest": 7}
    rng = np.random.default_rng(42)
    observed_fit_sizes = []
    original_fit = clustering.KMeans.fit

    def fit(self, matrix, *args, **kwargs):
        observed_fit_sizes.append(len(matrix))
        return original_fit(self, matrix, *args, **kwargs)

    monkeypatch.setattr(clustering.KMeans, "fit", fit)
    cache = tmp_path / "embeddings" / "clip.sqlite3"
    signature = "a" * 64
    with closing(embeddings._open_cache(cache)) as conn, conn:
        for split, count in sizes.items():
            vectors = rng.normal(size=(count, embeddings.EMBEDDING_DIM)).astype("<f4")
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            rows = []
            for index, vector in enumerate(vectors):
                image = f"images/{split}-{index}.jpg"
                key = hashlib.sha256(image.encode()).hexdigest()
                conn.execute("INSERT INTO embeddings VALUES (?, ?, ?)", (signature, key, vector.tobytes()))
                rows.append({"image": image, "sha256": key, "status": "ok", "is_unique_representative": True})
            payload = {"mode": "full", "status": "complete", "split": split,
                       "model_signature": signature, "rows": rows}
            embeddings._write_json_atomic(cache.with_name(f"{split}_manifest.json"), payload)
    clustering.run(tmp_path, tmp_path)
    assert observed_fit_sizes == [sizes["train"]] * 12
    pca = joblib.load(tmp_path / "labeled/clusters/models/pca_2d_train.joblib")
    assert pca.n_samples_ == sizes["train"]
