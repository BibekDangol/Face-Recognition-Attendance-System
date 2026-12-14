import pickle
import importlib.util
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import config
import face_store


class FaceStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        settings = {
            "DATA_DIR": str(self.root),
            "FACE_STORE_FILE": str(self.root / "faces.pkl"),
            "EMBEDDINGS_FILE": str(self.root / "embeddings.pkl"),
            "NAMES_FILE": str(self.root / "names.pkl"),
        }
        patcher = patch.multiple(config, **settings)
        patcher.start()
        self.addCleanup(patcher.stop)

    def legacy_pair(self):
        Path(config.EMBEDDINGS_FILE).write_bytes(pickle.dumps([[1.0, 0.0]]))
        Path(config.NAMES_FILE).write_bytes(pickle.dumps(["Alice"]))

    def test_new_store_and_add_remove_round_trip(self):
        self.assertEqual(face_store.load(), ([], []))
        face_store.add_person("Alice", [[1.0, 0.0]])
        face_store.add_person("Bob", [[0.0, 1.0]])
        self.assertEqual(face_store.registered_names(), {"Alice": 1, "Bob": 1})
        self.assertEqual(face_store.remove_person("ALICE"), 1)
        self.assertEqual(face_store.load(), ([[0.0, 1.0]], ["Bob"]))
        face_store.remove_person("Bob")
        self.assertEqual(face_store.load(), ([], []))

    def test_legacy_migration_keeps_backups_and_does_not_resurrect_deleted_users(self):
        self.legacy_pair()
        self.assertEqual(face_store.load(), ([[1.0, 0.0]], ["Alice"]))
        self.assertTrue(Path(config.FACE_STORE_FILE).exists())
        self.assertTrue(Path(config.EMBEDDINGS_FILE).exists())
        self.assertTrue(Path(config.NAMES_FILE).exists())
        face_store.remove_person("Alice")
        self.assertEqual(face_store.load(), ([], []))

    def test_missing_legacy_file_blocks_overwrite(self):
        self.legacy_pair()
        Path(config.NAMES_FILE).unlink()
        original = Path(config.EMBEDDINGS_FILE).read_bytes()
        with self.assertRaises(face_store.FaceDataError):
            face_store.add_person("Bob", [[0.0, 1.0]])
        self.assertEqual(Path(config.EMBEDDINGS_FILE).read_bytes(), original)
        self.assertFalse(Path(config.FACE_STORE_FILE).exists())

    def test_mismatched_legacy_files_are_not_migrated(self):
        self.legacy_pair()
        Path(config.NAMES_FILE).write_bytes(pickle.dumps([]))
        with self.assertRaises(face_store.FaceDataError):
            face_store.load()
        self.assertFalse(Path(config.FACE_STORE_FILE).exists())

    def test_corrupt_store_does_not_fall_back_to_stale_legacy_data(self):
        self.legacy_pair()
        Path(config.FACE_STORE_FILE).write_bytes(b"broken")
        with self.assertRaises(face_store.FaceDataError):
            face_store.add_person("Bob", [[0.0, 1.0]])
        self.assertEqual(Path(config.FACE_STORE_FILE).read_bytes(), b"broken")

    def test_invalid_payload_is_rejected(self):
        for payload in ({"version": 2}, {"version": 1, "embeddings": [], "names": ["Alice"]}):
            with self.subTest(payload=payload):
                Path(config.FACE_STORE_FILE).write_bytes(pickle.dumps(payload))
                with self.assertRaises(face_store.FaceDataError):
                    face_store.load()

    def test_failed_writes_preserve_previous_store_and_clean_temporary_files(self):
        face_store.add_person("Alice", [[1.0, 0.0]])
        original = Path(config.FACE_STORE_FILE).read_bytes()
        for target in ("face_store.pickle.dump", "face_store.os.fsync", "face_store.os.replace"):
            with self.subTest(target=target):
                with patch(target, side_effect=OSError("simulated write failure")):
                    with self.assertRaises(OSError):
                        face_store.add_person("Bob", [[0.0, 1.0]])
                self.assertEqual(Path(config.FACE_STORE_FILE).read_bytes(), original)
                self.assertEqual(list(self.root.glob(".faces-*")), [])
                self.assertEqual(face_store.registered_names(), {"Alice": 1})

    def test_read_waits_for_write_and_receives_complete_data(self):
        face_store.add_person("Alice", [[1.0, 0.0]])
        writing = threading.Event()
        release = threading.Event()
        reading = threading.Event()
        original_dump = pickle.dump

        def paused_dump(data, handle):
            writing.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release writer")
            return original_dump(data, handle)

        def read():
            reading.set()
            return face_store.load()

        with patch("face_store.pickle.dump", paused_dump), ThreadPoolExecutor(max_workers=2) as pool:
            writer = pool.submit(face_store.add_person, "Bob", [[0.0, 1.0]])
            try:
                self.assertTrue(writing.wait(5))
                reader = pool.submit(read)
                self.assertTrue(reading.wait(5))
                self.assertFalse(reader.done())
            finally:
                release.set()
            writer.result(timeout=5)
            self.assertEqual(reader.result(timeout=5), ([[1.0, 0.0], [0.0, 1.0]], ["Alice", "Bob"]))

    def test_concurrent_additions_do_not_lose_users(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: face_store.add_person(str(i), [[1.0, 0.0]]), range(20)))
        self.assertEqual(face_store.registered_names(), {str(i): 1 for i in range(20)})

    def test_empty_matcher_is_safe(self):
        matcher = face_store.FaceMatcher([], [])
        self.assertFalse(matcher)
        self.assertIsNone(matcher.match([1.0, 0.0]))

    def test_matcher_refreshes_after_addition_and_deletion(self):
        face_store.add_person("Alice", [[1.0, 0.0]])
        with face_store.matching_session() as first:
            self.assertEqual(first.match([1.0, 0.0]), "Alice")
        with face_store.matching_session() as unchanged:
            self.assertIs(first, unchanged)
        face_store.remove_person("Alice")
        with face_store.matching_session() as empty:
            self.assertFalse(empty)
            self.assertIsNone(empty.match([1.0, 0.0]))
        face_store.add_person("Bob", [[0.0, 1.0]])
        with face_store.matching_session() as updated:
            self.assertEqual(updated.match([0.0, 1.0]), "Bob")

    def test_deletion_waits_for_in_progress_recording(self):
        face_store.add_person("Alice", [[1.0, 0.0]])
        recording = threading.Event()
        release = threading.Event()
        deleting = threading.Event()

        def record():
            with face_store.matching_session() as matcher:
                self.assertEqual(matcher.match([1.0, 0.0]), "Alice")
                recording.set()
                if not release.wait(5):
                    raise TimeoutError("Test did not release recording")

        def delete():
            deleting.set()
            return face_store.remove_person("Alice")

        with ThreadPoolExecutor(max_workers=2) as pool:
            recorder = pool.submit(record)
            try:
                self.assertTrue(recording.wait(5))
                deletion = pool.submit(delete)
                self.assertTrue(deleting.wait(5))
                self.assertFalse(deletion.done())
            finally:
                release.set()
            recorder.result(timeout=5)
            self.assertEqual(deletion.result(timeout=5), 1)
        with face_store.matching_session() as matcher:
            self.assertIsNone(matcher.match([1.0, 0.0]))

    def test_active_attendance_refreshes_after_deletion_during_detection(self):
        # Load attendance with camera and database substitutes, avoiding model
        # initialization, hardware access, and writes to the real database.
        camera = MagicMock()
        database = MagicMock()
        database.log_attendance.return_value = True

        @contextmanager
        def camera_session():
            yield object(), 1

        camera.camera_session.side_effect = camera_session
        camera.is_current.return_value = True
        camera.to_mjpeg_chunk.return_value = b"frame"
        spec = importlib.util.spec_from_file_location(
            "attendance_under_test", Path(__file__).resolve().parents[1] / "attendance.py"
        )
        attendance = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"vision": camera, "database": database}):
            spec.loader.exec_module(attendance)

        face = {"embedding": [1.0, 0.0], "facial_area": {"x": 0, "y": 0}}
        camera.detect_faces.return_value = [face]
        face_store.add_person("Alice", [[1.0, 0.0]])
        stream = attendance.attendance_stream()
        self.addCleanup(stream.close)
        self.assertEqual(next(stream), b"frame")
        database.log_attendance.assert_called_once()
        database.log_attendance.reset_mock()
        attendance._next_allowed.clear()

        def delete_during_detection(frame):
            face_store.remove_person("Alice")
            return [face]

        camera.detect_faces.side_effect = delete_during_detection
        self.assertEqual(next(stream), b"frame")
        database.log_attendance.assert_not_called()
        camera.set_status.assert_called_with(recognized=[])

        # An active stream also picks up a newly registered person.
        camera.detect_faces.side_effect = None
        face_store.add_person("Bob", [[1.0, 0.0]])
        self.assertEqual(next(stream), b"frame")
        self.assertEqual(database.log_attendance.call_args.args[0], "Bob")
        camera.set_status.assert_called_with(recognized=["Bob"])


if __name__ == "__main__":
    unittest.main()
