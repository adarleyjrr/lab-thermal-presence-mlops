"""Retrieve only manifest members from the pinned LTDv2 ZIP using HTTP ranges."""

import argparse
import io
import json
import struct
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from thermal_presence.dataset import image_path, read_manifest, sha256_file

REVISION = "4431e6229f60e934843f2780b4829ec6939f3b9b"
ARCHIVE_SIZE = 47_950_810_034
ARCHIVE_URL = f"https://huggingface.co/datasets/vapaau/LTDv2/resolve/{REVISION}/data/frames.zip"
MAX_RANGE = 256 * 1024 * 1024


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class RangeReader(io.RawIOBase):
    """Seekable, bounded range transport. Never accepts a whole-archive response.

    ZIP directory ranges are cached by pinned revision and checksum. Image
    payloads are not cached here; their verified extracted files are reused.
    """

    def __init__(self, cache: Path | None = None) -> None:
        super().__init__()
        self.position = 0
        self.transferred = 0
        self.cache = cache

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        bases = {0: 0, 1: self.position, 2: ARCHIVE_SIZE}
        if whence not in bases or bases[whence] + offset < 0:
            raise ValueError("Invalid seek")
        self.position = bases[whence] + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        size = min(
            size if size >= 0 else ARCHIVE_SIZE - self.position, ARCHIVE_SIZE - self.position
        )
        if size <= 0:
            return b""
        if size > MAX_RANGE:
            raise ValueError(f"Range {size:,} exceeds safety limit; selective retrieval blocked")
        start, end = self.position, self.position + size - 1
        cached = self.cache / f"{start}-{end}.bin" if self.cache else None
        checksum = cached.with_suffix(".sha256") if cached else None
        if (
            cached
            and checksum
            and cached.exists()
            and checksum.exists()
            and (cached.stat().st_size == size and sha256_file(cached) == checksum.read_text())
        ):
            payload = cached.read_bytes()
        else:
            request = urllib.request.Request(
                ARCHIVE_URL,
                headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                expected = f"bytes {start}-{end}/{ARCHIVE_SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Server did not honor exact HTTP range; refusing download")
                payload = response.read(size + 1)
            if len(payload) != size:
                raise ValueError("Truncated or oversized HTTP range")
            self.transferred += len(payload)
            if cached and checksum:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(payload)
                checksum.write_text(sha256_file(cached))
        self.position += len(payload)
        return payload


def inspect_archive(
    cache: Path, references: list[str]
) -> tuple[list[zipfile.ZipInfo], dict[str, int]]:
    reader = RangeReader(cache / REVISION)
    with zipfile.ZipFile(reader) as archive:
        entries = archive.infolist()
        by_name = {info.filename: info for info in entries}
        if len(by_name) != len(entries):
            raise ValueError("Duplicate ZIP member names")
        missing = set(references) - by_name.keys()
        if missing:
            raise ValueError(f"Manifest paths absent from archive: {sorted(missing)}")
        selected = [by_name[name] for name in references]
        for info in selected:
            if info.flag_bits & 1 or info.compress_type not in (
                zipfile.ZIP_STORED,
                zipfile.ZIP_DEFLATED,
            ):
                raise ValueError(f"Unsupported ZIP member: {info.filename}")
            if info.file_size > 16 * 1024 * 1024:
                raise ValueError(f"Unexpectedly large image: {info.filename}")
    compressed = sum(i.compress_size for i in selected)
    return selected, {
        "archive_bytes": ARCHIVE_SIZE,
        "archive_members": len(entries),
        "matched_manifest_members": len(selected),
        "directory_bytes_transferred_this_run": reader.transferred,
        "selected_compressed_bytes": compressed,
        "selected_uncompressed_bytes": sum(i.file_size for i in selected),
        # Local extra fields can differ from the directory; 65535 is their ZIP limit.
        "image_transfer_upper_bound_bytes": compressed
        + sum(30 + len(i.filename.encode("utf-8")) + 65535 for i in selected),
    }


def fetch_member(info: zipfile.ZipInfo) -> tuple[bytes, int]:
    reader = RangeReader()
    reader.seek(info.header_offset)
    header = reader.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Invalid local ZIP header")
    flags, method = struct.unpack_from("<HH", header, 6)
    name_length, extra_length = struct.unpack_from("<HH", header, 26)
    if flags & 1 or method != info.compress_type:
        raise ValueError("Local ZIP header disagrees with directory")
    block = reader.read(name_length + extra_length + info.compress_size)
    name = block[:name_length].decode("utf-8" if flags & 0x800 else "cp437")
    if name != info.filename:
        raise ValueError("Local ZIP member name disagrees with directory")
    payload = block[name_length + extra_length :]
    if method == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, -15)
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"ZIP size/CRC mismatch: {name}")
    return payload, reader.transferred


def verify_image(path: Path, expected: tuple[int | None, int | None]) -> dict[str, Any]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        if any(want is not None and actual != want for actual, want in zip(image.size, expected)):
            raise ValueError(f"Image dimensions {image.size} != {expected}: {path}")
        return {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "width": width,
            "height": height,
            "mode": image.mode,
            "expected_width": expected[0],
            "expected_height": expected[1],
        }


def retrieve(
    manifest: Path, annotations: Path, image_root: Path, inspect_only: bool = False
) -> dict[str, Any]:
    rows = read_manifest(manifest)
    metadata = json.loads(manifest.with_suffix(".json").read_text())
    if metadata["dataset_revision"] != REVISION:
        raise ValueError("Retrieval supports only the pinned LTDv2 revision")
    if sha256_file(annotations) != metadata["source_sha256"]:
        raise ValueError("Annotation source hash differs from manifest provenance")
    images = {str(i["id"]): i for i in json.loads(annotations.read_bytes())["images"]}
    dimensions = {}
    for row in rows:
        source = images[row["frame_id"]]
        if source["file_name"] != row["image_reference"]:
            raise ValueError("Manifest path differs from source annotations")
        image_path(image_root, row["image_reference"])
        dimensions[row["image_reference"]] = (source.get("width"), source.get("height"))
    selected, estimate = inspect_archive(
        image_root / ".zip-directory", [r["image_reference"] for r in rows]
    )
    plan = {
        "dataset_revision": REVISION,
        "archive_url": ARCHIVE_URL,
        "manifest_sha256": sha256_file(manifest),
        **estimate,
    }
    write_json(image_root / "retrieval-plan.json", plan)
    print(json.dumps(plan, indent=2), flush=True)
    if inspect_only:
        return plan
    report_path = image_root / "retrieval.json"
    previous = json.loads(report_path.read_text()) if report_path.exists() else {}
    prior_files = previous.get("files", {}) if previous.get("dataset_revision") == REVISION else {}
    report: dict[str, Any] = {
        **plan,
        "files": {},
        "reused": 0,
        "downloaded": 0,
        "image_bytes_transferred_this_run": 0,
    }

    def process(info: zipfile.ZipInfo) -> tuple[str, dict[str, Any], int, bool]:
        path = image_path(image_root, info.filename)
        old = prior_files.get(info.filename)
        if old and path.exists() and sha256_file(path) == old["sha256"]:
            return info.filename, verify_image(path, dimensions[info.filename]), 0, True
        payload, transferred = fetch_member(info)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(payload)
        try:
            verified = verify_image(temporary, dimensions[info.filename])
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return info.filename, verified, transferred, False

    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, verified, transferred, reused in pool.map(process, selected):
            report["files"][name] = verified
            report["reused" if reused else "downloaded"] += 1
            report["image_bytes_transferred_this_run"] += transferred
            write_json(report_path, report)
    print(
        f"Verified {len(report['files'])} images; downloaded {report['downloaded']}, reused {report['reused']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument(
        "--inspect-only", action="store_true", help="Match directory and estimate; fetch no images"
    )
    args = parser.parse_args()
    retrieve(args.manifest, args.annotations, args.image_root, args.inspect_only)


if __name__ == "__main__":
    main()
