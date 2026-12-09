import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from thermal_presence.data import (
    FrameRecord,
    build_manifest,
    frame_records,
    select_frames,
    validate_splits,
)


def fixture() -> dict[str, Any]:
    document: dict[str, Any] = {
        "categories": [{"id": 1, "name": "person"}, {"id": 4, "name": "vehicle"}],
        "images": [],
        "annotations": [],
    }
    for date in range(1, 7):
        for frame in range(8):
            identifier = date * 100 + frame
            document["images"].append(
                {
                    "id": identifier,
                    "fully_annotated": True,
                    "file_name": f"frames/202005{date:02}/clip_1_1200/image_{frame:04}.jpg",
                }
            )
            if frame % 2:
                document["annotations"].append(
                    {"image_id": identifier, "category_id": 1, "bbox": [1, 2, 3, 4]}
                )
    return document


class DataTests(unittest.TestCase):
    def test_labels_including_empty_and_nonperson(self):
        doc = fixture()
        doc["annotations"].append({"image_id": 100, "category_id": 4, "bbox": [0, 0, 5, 5]})
        rows, excluded = frame_records(doc)
        self.assertEqual(excluded, {})
        self.assertEqual({r["frame_id"]: r["label"] for r in rows}["100"], 0)
        self.assertEqual(sum(r["label"] for r in rows), 24)

    def test_missing_array_is_never_negative(self):
        doc = fixture()
        del doc["annotations"]
        rows, excluded = frame_records(doc, assume_complete=True)
        self.assertEqual(rows, [])
        self.assertEqual(excluded, {"missing_annotations": 48})

    def test_completeness_must_be_explicit(self):
        doc = fixture()
        for image in doc["images"]:
            del image["fully_annotated"]
        rows, excluded = frame_records(doc)
        self.assertEqual(len(rows), 24)
        self.assertEqual(excluded, {"unconfirmed_completeness": 24})
        self.assertEqual(len(frame_records(doc, assume_complete=True)[0]), 48)
        doc["images"][0]["fully_annotated"] = False
        self.assertEqual(len(frame_records(doc, assume_complete=True)[0]), 47)

    def test_ambiguous_box_excluded(self):
        doc = fixture()
        doc["annotations"].append({"image_id": 100, "category_id": 1, "bbox": [0, 0, -1, 2]})
        self.assertEqual(frame_records(doc)[1], {"ambiguous_annotations": 1})

    def test_official_test_partition_is_unknown(self):
        doc = fixture()
        doc["info"] = {"partition": "Test-set"}
        self.assertEqual(frame_records(doc, assume_complete=True)[0], [])

    def test_sampling_deterministic_and_order_independent(self):
        rows, _ = frame_records(fixture())
        first = select_frames(rows, seed=42, per_label=2)
        self.assertEqual(first, select_frames(list(reversed(rows)), seed=42, per_label=2))
        self.assertNotEqual(first, select_frames(rows, seed=43, per_label=2))
        self.assertEqual(first[1], select_frames(rows, seed=42, per_label=3)[1])
        self.assertEqual(len(first[0]), 12)
        validate_splits(first[0])

    def test_leakage_detection(self):
        rows, _ = select_frames(frame_records(fixture())[0])
        bad = copy.deepcopy(rows)
        duplicate = rows[0].copy()
        duplicate["split"] = "test"
        bad.append(duplicate)
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_splits(bad)

    def test_insufficient_groups(self):
        rows = frame_records(fixture())[0]
        with self.assertRaisesRegex(ValueError, "three distinct groups"):
            select_frames([r for r in rows if r["group_id"] < "20200503"])

    def test_single_label_groups_and_mixed_groups(self):
        for mixed in range(4):
            rows: list[FrameRecord] = []
            for group in range(mixed):
                for label in (0, 1):
                    rows.append(
                        FrameRecord(
                            frame_id=f"m{group}-{label}",
                            image_reference="synthetic.jpg",
                            group_id=f"m{group}",
                            label=label,
                        )
                    )
            for label in (0, 1):
                for group in range(3 - mixed):
                    rows.append(
                        FrameRecord(
                            frame_id=f"s{label}-{group}",
                            image_reference="synthetic.jpg",
                            group_id=f"s{label}-{group}",
                            label=label,
                        )
                    )
            validate_splits(select_frames(rows)[0])

    def test_date_grouping_keeps_clips_together(self):
        doc = fixture()
        doc["images"][0]["file_name"] = "frames/20200501/clip_2_1300/image_0000.jpg"
        self.assertEqual(len({r["group_id"] for r in frame_records(doc)[0]}), 6)
        self.assertEqual(len({r["group_id"] for r in frame_records(doc, "clip")[0]}), 7)

    def test_reproducible_files_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text(json.dumps(fixture()))
            output = root / "manifest.csv"
            metadata = build_manifest(source, output, "a" * 40, per_label=2)
            before = (output.read_bytes(), output.with_suffix(".json").read_bytes())
            build_manifest(source, output, "a" * 40, per_label=2)
            self.assertEqual(
                before, (output.read_bytes(), output.with_suffix(".json").read_bytes())
            )
            self.assertEqual(metadata["excluded_unknown"], 0)
            self.assertEqual(metadata["per_split_label_counts"]["train"], {"0": 2, "1": 2})
            with output.open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 12)
            with self.assertRaisesRegex(ValueError, "pinned"):
                build_manifest(source, output, "main")
            doc = fixture()
            del doc["annotations"]
            source.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "Excluded unknown frames: 48"):
                build_manifest(source, root / "failed.csv", "a" * 40)
            self.assertFalse((root / "failed.csv").exists())


if __name__ == "__main__":
    unittest.main()
