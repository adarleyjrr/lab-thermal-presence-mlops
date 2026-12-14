"""Prepare a SageMaker CreateTrainingJob request and its input tree without AWS access."""

import argparse
import json
import re
import shutil
from pathlib import Path

from thermal_presence.dataset import image_path, read_manifest, sha256_file
from thermal_presence.retrieve import write_json


def stage_inputs(manifest: Path, image_root: Path, destination: Path) -> None:
    metadata = manifest.with_suffix(".json")
    report = json.loads((image_root / "retrieval.json").read_text())
    revision = json.loads(metadata.read_text())["dataset_revision"]
    if report["manifest_sha256"] != sha256_file(manifest) or report["dataset_revision"] != revision:
        raise ValueError("Retrieval report does not match the manifest and dataset revision")

    destination.mkdir()
    shutil.copyfile(manifest, destination / "presence.csv")
    shutil.copyfile(metadata, destination / "presence.json")
    for row in read_manifest(manifest):
        if row["split"] == "test":
            continue
        reference = row["image_reference"]
        source = image_path(image_root, reference)
        target = image_path(destination, reference)
        if target.exists():
            raise ValueError(f"Duplicate staging path: {reference}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256_file(target) != report["files"][reference]["sha256"]:
            raise ValueError(f"Image differs from retrieval report: {reference}")


def prepare_job(manifest: Path, image_root: Path, stack_outputs: Path, output_dir: Path) -> None:
    name = output_dir.name
    if len(name) > 63 or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise ValueError("Use a job name of up to 63 lowercase letters, digits and single hyphens")
    outputs = {
        item["OutputKey"]: item["OutputValue"] for item in json.loads(stack_outputs.read_text())
    }
    bucket = f"s3://{outputs['Bucket']}"
    job = {
        "TrainingJobName": name,
        "RoleArn": outputs["RoleArn"],
        "AlgorithmSpecification": {
            "TrainingImage": f"{outputs['RepositoryUri']}:{name}",
            "TrainingInputMode": "File",
        },
        "InputDataConfig": [
            {
                "ChannelName": "training",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"{bucket}/inputs/{name}/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        "OutputDataConfig": {"S3OutputPath": f"{bucket}/outputs"},
        "ResourceConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 1, "VolumeSizeInGB": 10},
        "StoppingCondition": {"MaxRuntimeInSeconds": 600},
        "EnableNetworkIsolation": True,
        "ProfilerConfig": {"DisableProfiler": True},
        "HyperParameters": {
            "epochs": "3",
            "batch-size": "8",
            "learning-rate": "0.001",
            "seed": "42",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    stage_inputs(manifest, image_root, output_dir / "input")
    write_json(output_dir / "job.json", job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--stack-outputs", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory named for the job"
    )
    args = parser.parse_args()
    prepare_job(args.manifest, args.image_root, args.stack_outputs, args.output_dir)


if __name__ == "__main__":
    main()
