"""Stores registered faces together, using atomic file replacement."""
from __future__ import annotations

import os
import pickle
import threading
import tempfile
from contextlib import contextmanager

import numpy as np

import config

_lock = threading.RLock()
_revision = 0
_cached_matcher = None
_cached_matcher_key = None


class FaceDataError(ValueError):
    """Saved face data could not be read safely."""


def _read(path):
    try:
        with open(path, "rb") as handle:
            return pickle.load(handle)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError) as exc:
        raise FaceDataError(f"Cannot read face data at {path}; restore a valid backup.") from exc


def _validate(embeddings, names):
    if not isinstance(embeddings, (list, tuple, np.ndarray)) or not isinstance(names, (list, tuple)):
        raise FaceDataError("Face data must contain embeddings and a list of names.")
    if len(embeddings) != len(names) or any(not isinstance(name, str) for name in names):
        raise FaceDataError("Face data has mismatched embeddings and names or invalid names.")
    return list(embeddings), list(names)


def load() -> tuple[list, list]:
    """Load faces, migrating a complete legacy pair without deleting its backups."""
    with _lock:
        if os.path.exists(config.FACE_STORE_FILE):
            data = _read(config.FACE_STORE_FILE)
            if not isinstance(data, dict) or data.get("version") != 1:
                raise FaceDataError("Unsupported face data format; restore a valid backup.")
            return _validate(data.get("embeddings"), data.get("names"))

        has_embeddings = os.path.exists(config.EMBEDDINGS_FILE)
        has_names = os.path.exists(config.NAMES_FILE)
        if has_embeddings != has_names:
            raise FaceDataError("One legacy face data file is missing; restore the complete pair before saving.")
        if not has_embeddings:
            return [], []
        embeddings, names = _validate(_read(config.EMBEDDINGS_FILE), _read(config.NAMES_FILE))
        _save(embeddings, names)
        return embeddings, names


def _save(embeddings: list, names: list) -> None:
    global _revision
    with _lock:
        embeddings, names = _validate(embeddings, names)
        directory = os.path.dirname(os.path.abspath(config.FACE_STORE_FILE))
        os.makedirs(directory, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=directory, prefix=".faces-", delete=False) as handle:
                temporary_path = handle.name
                pickle.dump({"version": 1, "embeddings": embeddings, "names": names}, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, config.FACE_STORE_FILE)
            _revision += 1
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)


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


@contextmanager
def matching_session():
    """Use current faces and finish recording before a concurrent deletion returns.

    Rebuild the matcher only after a successful storage update. Call this after
    face detection so slow inference does not block registration or deletion.
    """
    global _cached_matcher, _cached_matcher_key
    with _lock:
        if _cached_matcher_key != (config.FACE_STORE_FILE, _revision):
            _cached_matcher = FaceMatcher(*load())
            _cached_matcher_key = (config.FACE_STORE_FILE, _revision)
        yield _cached_matcher


class FaceMatcher:
    """Finds the closest registered face by cosine distance (vectorised)."""

    def __init__(self, embeddings: list, names: list):
        self._names = list(names)
        if not self._names:
            self._matrix = np.empty((0, 0), dtype=np.float32)
            return
        matrix = np.asarray(embeddings, dtype=np.float32)
        self._matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def __bool__(self) -> bool:
        return len(self._names) > 0

    def match(self, embedding) -> str | None:
        if not self:
            return None
        vec = np.asarray(embedding, dtype=np.float32)
        vec /= np.linalg.norm(vec)
        distances = 1.0 - self._matrix @ vec
        best = int(np.argmin(distances))
        return self._names[best] if distances[best] < config.MATCH_THRESHOLD else None
