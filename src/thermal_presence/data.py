"""Build group-disjoint binary presence manifests from LTDv2 COCO annotations."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, TypedDict, Union


class FrameRecord(TypedDict):
    frame_id: str
    image_reference: str
    group_id: str
    label: int


class ManifestRow(FrameRecord):
    split: str


SPLITS = ("train", "validation", "test")


def frame_records(
    document: dict[str, Any], grouping: str = "date", assume_complete: bool = False
) -> tuple[list[FrameRecord], dict[str, int]]:
    """Missing annotations are unknown. Explicit completeness overrides inference."""
    if grouping not in ("date", "clip"):
        raise ValueError("grouping must be date or clip")
    categories = document.get("categories", [])
    if [c["id"] for c in categories if c.get("name", "").lower() == "person"] != [1]:
        raise ValueError("Expected LTDv2 person category id 1")
    images = document.get("images")
    if not isinstance(images, list):
        raise ValueError("Expected a COCO images array")
    ids = [str(i["id"]) for i in images]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image IDs")
    annotations = document.get("annotations")
    has_annotations = isinstance(annotations, list)
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations if has_annotations else []:
        by_image[str(annotation["image_id"])].append(annotation)
    if set(by_image) - set(ids):
        raise ValueError("Annotations reference unknown image IDs")
    known_categories = {c["id"] for c in categories}

    def valid(box: dict[str, Any]) -> bool:
        bbox = box.get("bbox")
        return (
            box.get("category_id") in known_categories
            and isinstance(bbox, list)
            and len(bbox) == 4
            and all(type(v) in (int, float) and math.isfinite(v) for v in bbox)
            and bbox[0] >= 0
            and bbox[1] >= 0
            and bbox[2] > 0
            and bbox[3] > 0
            and not box.get("ignore", False)
        )

    excluded: Counter[str] = Counter()
    records: list[FrameRecord] = []
    seen_paths: set[str] = set()
    is_test = "test" in str(document.get("info", {}).get("partition", "")).lower()
    for image in images:
        reference = image["file_name"]
        if not re.fullmatch(r"frames/\d{8}/clip_[^/]+/[^/]+\.(jpg|png|jpeg)", reference):
            raise ValueError(f"Unexpected LTDv2 image path: {reference!r}")
        parts = reference.split("/")
        if ".." in parts or reference in seen_paths:
            raise ValueError("Unsafe or duplicate image path")
        seen_paths.add(reference)
        boxes = by_image[str(image["id"])]
        if is_test or not has_annotations:
            excluded["missing_annotations"] += 1
            continue
        if any(valid(b) and b["category_id"] == 1 for b in boxes):
            label = 1
        elif any(not valid(b) for b in boxes):
            excluded["ambiguous_annotations"] += 1
            continue
        elif image.get("fully_annotated", assume_complete) is True:
            label = 0
        else:
            excluded["unconfirmed_completeness"] += 1
            continue
        group = parts[1] if grouping == "date" else "/".join(parts[1:3])
        records.append(
            FrameRecord(
                frame_id=str(image["id"]), image_reference=reference, group_id=group, label=label
            )
        )
    return sorted(records, key=lambda r: r["frame_id"]), dict(sorted(excluded.items()))


def validate_splits(rows: list[ManifestRow]) -> None:
    groups: dict[str, set[str]] = defaultdict(set)
    labels: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        groups[row["group_id"]].add(row["split"])
        labels[row["split"]].add(row["label"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Group leakage across splits")
    if any(labels[s] != {0, 1} for s in SPLITS):
        raise ValueError("Each split must contain both binary labels")


def select_frames(
    records: list[FrameRecord], seed: int = 42, per_label: int = 10
) -> tuple[list[ManifestRow], dict[str, str]]:
    """Assign whole groups first, balancing group counts, then sample each label."""
    if per_label < 1:
        raise ValueError("per-label must be at least 1")
    rng = random.Random(seed)
    groups: dict[str, list[FrameRecord]] = defaultdict(list)
    for record in sorted(records, key=lambda r: r["frame_id"]):
        groups[record["group_id"]].append(record)
    signatures = {g: frozenset(r["label"] for r in rows) for g, rows in groups.items()}
    for label in (0, 1):
        if sum(label in s for s in signatures.values()) < 3:
            raise ValueError(
                f"Slice cannot support both labels in all splits: label {label} "
                "must occur in at least three distinct groups. Use a larger slice."
            )
    assignments: dict[str, str] = {}
    coverage: dict[str, set[int]] = {s: set() for s in SPLITS}
    sizes: Counter[str] = Counter()
    for signature in (frozenset((0, 1)), frozenset((0,)), frozenset((1,))):
        bucket = sorted(g for g in groups if signatures[g] == signature)
        rng.shuffle(bucket)
        for group in bucket:
            split = min(
                SPLITS, key=lambda s: (len(signature & coverage[s]), sizes[s], SPLITS.index(s))
            )
            assignments[group] = split
            coverage[split].update(signature)
            sizes[split] += 1
    selected: list[ManifestRow] = []
    for split in SPLITS:
        for label in (0, 1):
            candidates = sorted(
                (r for r in records if assignments[r["group_id"]] == split and r["label"] == label),
                key=lambda r: r["frame_id"],
            )
            if not candidates:
                raise ValueError(f"Split {split} has no label {label}; use a larger slice")
            for record in rng.sample(candidates, min(per_label, len(candidates))):
                selected.append(ManifestRow(**record, split=split))
    selected.sort(key=lambda r: (SPLITS.index(r["split"]), r["frame_id"]))
    validate_splits(selected)
    return selected, dict(sorted(assignments.items()))


def build_manifest(
    annotations: Union[str, Path],
    output: Union[str, Path],
    revision: str,
    grouping: str = "date",
    seed: int = 42,
    per_label: int = 10,
    assume_complete: bool = False,
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("dataset-revision must be a pinned 40-character commit SHA")
    output = Path(output)
    if output.suffix.lower() != ".csv":
        raise ValueError("output must end in .csv")
    if Path(annotations).resolve() in (output.resolve(), output.with_suffix(".json").resolve()):
        raise ValueError("output must not overwrite source annotations")
    raw = Path(annotations).read_bytes()
    document = json.loads(raw)
    records, excluded = frame_records(document, grouping, assume_complete)
    try:
        rows, assignments = select_frames(records, seed, per_label)
    except ValueError as error:
        raise ValueError(
            f"{error} Excluded unknown frames: {sum(excluded.values())} "
            f"({json.dumps(excluded, sort_keys=True)})."
        ) from error
    metadata = {
        "dataset": "vapaau/LTDv2",
        "dataset_revision": revision,
        "source_file": Path(annotations).name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_partition": document.get("info", {}).get("partition"),
        "grouping_rule": "image path date" if grouping == "date" else "image path date/clip",
        "split_rule": "mixed groups first, then label coverage and balanced group counts; v1",
        "selection_criteria": {
            "per_split_per_label_max": per_label,
            "assume_complete": assume_complete,
            "person_category_id": 1,
        },
        "seed": seed,
        "input_frames": len(document["images"]),
        "eligible_frames": len(records),
        "excluded_unknown": sum(excluded.values()),
        "exclusion_reasons": excluded,
        "group_assignments": assignments,
        "per_split_label_counts": {
            s: {
                str(label): sum(r["split"] == s and r["label"] == label for r in rows)
                for label in (0, 1)
            }
            for s in SPLITS
        },
        "images_downloaded_or_verified": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["frame_id", "image_reference", "group_id", "split", "label"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="CSV path, normally under data/")
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--group-by", choices=("date", "clip"), default="date")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-label", type=int, default=10)
    parser.add_argument(
        "--assume-complete",
        action="store_true",
        help="Assert exhaustive labeled COCO annotations for implicit negatives",
    )
    args = parser.parse_args()
    try:
        metadata = build_manifest(
            args.annotations,
            args.output,
            args.dataset_revision,
            args.group_by,
            args.seed,
            args.per_label,
            args.assume_complete,
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {k: metadata[k] for k in ("excluded_unknown", "per_split_label_counts")}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
