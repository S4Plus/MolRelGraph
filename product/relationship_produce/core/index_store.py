import json
import os

import numpy as np

try:
    import faiss
except Exception:
    faiss = None


def get_index_dir(output_dir):
    index_dir = os.path.join(output_dir, "indexes")
    if not os.path.exists(index_dir):
        os.makedirs(index_dir)
    return index_dir


def get_index_paths(output_dir, name):
    index_dir = get_index_dir(output_dir)
    return {
        "ids": os.path.join(index_dir, f"{name}_ids.json"),
        "vectors": os.path.join(index_dir, f"{name}_vectors.npy"),
        "faiss": os.path.join(index_dir, f"{name}.faiss"),
    }


def save_index_bundle(output_dir, name, mol_ids, vectors):
    paths = get_index_paths(output_dir, name)
    with open(paths["ids"], "w", encoding="utf-8") as f:
        json.dump([str(x) for x in mol_ids], f, ensure_ascii=False)
    np.save(paths["vectors"], np.asarray(vectors, dtype=np.float32))

    if faiss is not None and len(vectors) > 0:
        index = faiss.IndexFlatIP(int(vectors.shape[1]))
        index.add(np.asarray(vectors, dtype=np.float32))
        faiss.write_index(index, paths["faiss"])


def load_index_bundle(output_dir, name):
    paths = get_index_paths(output_dir, name)
    if not os.path.exists(paths["ids"]) or not os.path.exists(paths["vectors"]):
        return None

    with open(paths["ids"], "r", encoding="utf-8") as f:
        mol_ids = json.load(f)
    vectors = np.load(paths["vectors"])
    index = None
    if faiss is not None and os.path.exists(paths["faiss"]):
        try:
            index = faiss.read_index(paths["faiss"])
        except Exception:
            index = None
    return {"mol_ids": mol_ids, "vectors": np.asarray(vectors, dtype=np.float32), "index": index}


def search_topk(bundle, query_vectors, top_k):
    vectors = bundle["vectors"]
    if vectors.size == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.int32)

    query_vectors = np.asarray(query_vectors, dtype=np.float32)
    k = min(max(1, int(top_k)), len(vectors))
    index = bundle.get("index")
    if index is not None:
        return index.search(query_vectors, k)

    scores = query_vectors @ vectors.T
    kth = max(0, min(k - 1, scores.shape[1] - 1))
    neighbors = np.argpartition(-scores, kth=kth, axis=1)[:, :k]
    top_scores = np.take_along_axis(scores, neighbors, axis=1)
    order = np.argsort(-top_scores, axis=1)
    neighbors = np.take_along_axis(neighbors, order, axis=1)
    top_scores = np.take_along_axis(top_scores, order, axis=1)
    return top_scores.astype(np.float32), neighbors.astype(np.int32)
