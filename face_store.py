"""Stores registered faces: one embedding list plus a parallel list of names."""
import os
import pickle
import threading

import numpy as np

import config

_lock = threading.Lock()


def load() -> tuple[list, list]:
    """Return (embeddings, names). Both are empty if nothing is registered."""
    if os.path.exists(config.EMBEDDINGS_FILE) and os.path.exists(config.NAMES_FILE):
        with open(config.EMBEDDINGS_FILE, "rb") as f_emb, open(config.NAMES_FILE, "rb") as f_name:
            embeddings, names = pickle.load(f_emb), pickle.load(f_name)
        if len(embeddings) != len(names):
            raise ValueError(
                f"Face data is corrupt: {len(embeddings)} embeddings but {len(names)} names."
            )
        return embeddings, names
    return [], []


def _save(embeddings: list, names: list) -> None:
    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(config.EMBEDDINGS_FILE, "wb") as f_emb, open(config.NAMES_FILE, "wb") as f_name:
        pickle.dump(embeddings, f_emb)
        pickle.dump(names, f_name)


def add_person(name: str, embeddings: list) -> None:
    """Append a person's embeddings to storage."""
    with _lock:
        all_embeddings, all_names = load()
        all_embeddings.extend(embeddings)
        all_names.extend([name] * len(embeddings))
        _save(all_embeddings, all_names)


def remove_person(name: str) -> int:
    """Delete every embedding stored for `name`. Returns how many were removed."""
    with _lock:
        embeddings, names = load()
        keep = [i for i, n in enumerate(names) if n.casefold() != name.casefold()]
        removed = len(names) - len(keep)
        if removed:
            _save([embeddings[i] for i in keep], [names[i] for i in keep])
        return removed


def registered_names() -> dict[str, int]:
    """Map each registered name to its number of stored samples."""
    counts: dict[str, int] = {}
    for n in load()[1]:
        counts[n] = counts.get(n, 0) + 1
    return counts


def is_registered(name: str) -> bool:
    return any(n.casefold() == name.casefold() for n in registered_names())


class FaceMatcher:
    """Finds the closest registered face by cosine distance (vectorised)."""

    def __init__(self, embeddings: list, names: list):
        matrix = np.asarray(embeddings, dtype=np.float32)
        self._matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        self._names = names

    def __bool__(self) -> bool:
        return len(self._names) > 0

    def match(self, embedding) -> str | None:
        vec = np.asarray(embedding, dtype=np.float32)
        vec /= np.linalg.norm(vec)
        distances = 1.0 - self._matrix @ vec
        best = int(np.argmin(distances))
        return self._names[best] if distances[best] < config.MATCH_THRESHOLD else None
