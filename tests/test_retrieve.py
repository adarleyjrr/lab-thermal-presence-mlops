import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tests.support import write_fixture
from thermal_presence.dataset import read_manifest, sha256_file
from thermal_presence.retrieve import REVISION, RangeReader, retrieve, verify_image


class Response(io.BytesIO):
    def __init__(self, payload: bytes, status: int, content_range: str):
        super().__init__(payload)
        self.status = status
        self.headers = {"Content-Range": content_range}


class RetrievalTests(unittest.TestCase):
    def test_selective_download_verified_reuse_and_corrupt_file_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_fixture(root, include_test=True)
            rows = read_manifest(manifest)
            source = root / "source.json"
            source.write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "id": r["frame_id"],
                                "file_name": r["image_reference"],
                                "width": 4,
                                "height": 2,
                            }
                            for r in rows
                        ]
                    }
                )
            )
            manifest.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "dataset_revision": REVISION,
                        "source_sha256": sha256_file(source),
                    }
                )
            )
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for row in rows:
                    archive.write(root / row["image_reference"], row["image_reference"])
                archive.writestr("unselected.jpg", b"do not fetch this image")
            payload = buffer.getvalue()

            def open_range(request, timeout):
                start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
                return Response(
                    payload[start : end + 1], 206, f"bytes {start}-{end}/{len(payload)}"
                )

            destination = root / "download"
            with (
                patch("thermal_presence.retrieve.ARCHIVE_SIZE", len(payload)),
                patch(
                    "thermal_presence.retrieve.urllib.request.urlopen", side_effect=open_range
                ) as network,
            ):
                plan = retrieve(manifest, source, destination, inspect_only=True)
                self.assertEqual(plan["matched_manifest_members"], 6)
                self.assertEqual(plan["archive_members"], 7)
                self.assertFalse((destination / "train/0.png").exists())
                network.reset_mock()
                first = retrieve(manifest, source, destination)
                self.assertEqual(first["downloaded"], 6)
                self.assertEqual(network.call_count, 12)  # Header and payload per image.
                self.assertFalse((destination / "unselected.jpg").exists())
                for row in rows:
                    self.assertEqual(
                        sha256_file(destination / row["image_reference"]),
                        sha256_file(root / row["image_reference"]),
                    )
                network.reset_mock()
                second = retrieve(manifest, source, destination)
                self.assertEqual(second["reused"], 6)
                self.assertEqual(second["image_bytes_transferred_this_run"], 0)
                network.assert_not_called()
                (destination / "train/0.png").write_bytes(b"corrupt")
                repaired = retrieve(manifest, source, destination)
                self.assertEqual(repaired["downloaded"], 1)
                self.assertEqual(repaired["reused"], 5)
                self.assertEqual(network.call_count, 2)

    def test_refuses_whole_archive_response_before_reading_body(self):
        response = Response(b"whole archive", 200, "")
        with patch("thermal_presence.retrieve.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "exact HTTP range"):
                RangeReader().read(10)

    def test_dimension_mismatch_and_decode_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_fixture(root)
            path = root / "train/0.png"
            with self.assertRaisesRegex(ValueError, "dimensions"):
                verify_image(path, (3, 2))
            self.assertEqual(verify_image(path, (None, None))["width"], 4)
            path.write_bytes(b"not an image")
            with self.assertRaises(OSError):
                verify_image(path, (4, 2))
