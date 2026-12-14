# First AWS training job

[Back to the roadmap](../README.md#roadmap)

Run from the repository root in one Bash session. This is a **billable, manual
smoke test**, not an automated pipeline or a benchmark. The job requests one
`ml.m5.large`, 10 GiB of storage, three epochs and a 600-second runtime limit.
The limit is not a spending cap. Storage and logs can outlive the job.

## Before publishing

- Run `make setup`, `make check` and `make container-smoke`. The synthetic tests
  require no AWS account. For real data, [build the manifest](../README.md#reproduce-the-local-manifest)
  and [retrieve the images](training.md#retrieve-the-manifest-images).
- Install AWS CLI v2, Docker with Buildx and `jq`. Select an authenticated AWS
  profile and a region with quota for one `ml.m5.large` **training** instance.
  Keep the stack, image, bucket and job in the same account and region.
- A provisioning identity needs CloudFormation and permission to manage the
  resources in [the template](../configs/aws-training.yaml). The template creates
  an encrypted, public-access-blocked bucket, an immutable-tag private repository
  and a SageMaker execution role. It does not change your own permissions.
- The operator needs stack read access, ECR login and push, S3 upload to `inputs/`
  and download from `outputs/`, SageMaker create/describe/stop training job,
  CloudWatch Logs read access and `iam:PassRole` on **only the stack role** with
  `iam:PassedToService` set to `sagemaker.amazonaws.com`. Do not use the execution
  role as the CLI identity or put credentials in the image or hyperparameters.

```bash
set -euo pipefail
export AWS_REGION=us-east-1 AWS_PAGER=''
stack=thermal-training
aws sts get-caller-identity
```

Confirm the account and region before creating resources. The execution role
trusts SageMaker in this account, reads inputs, writes outputs, pulls the image
and publishes logs and metrics. Network isolation keeps the training process
offline; SageMaker performs the transfers.

```bash
aws cloudformation deploy --stack-name "$stack" --capabilities CAPABILITY_IAM \
  --template-file configs/aws-training.yaml --no-fail-on-empty-changeset
mkdir -p runs
aws cloudformation describe-stacks --stack-name "$stack" \
  --query 'Stacks[0].Outputs' --output json > runs/stack.json
```

## Stage and inspect locally

Use a fresh job name for every attempt. It identifies the local directory,
ECR tag, S3 input prefix and SageMaker job. The preparation command itself
does not access AWS. It checks the retrieval report against the manifest hash,
dataset revision and staged image hashes. A failed attempt does not produce a
job request; do not upload a partial directory.

```bash
job="thermal-$(date -u +%Y%m%d-%H%M%S)"
run="runs/$job"
.venv/bin/python -m thermal_presence.aws_job \
  --manifest data/ltdv2/presence.csv --image-root data/ltdv2 \
  --stack-outputs runs/stack.json --output-dir "$run"
jq . "$run/job.json"
find "$run/input" -type f | wc -l
image=$(jq -er .AlgorithmSpecification.TrainingImage "$run/job.json")
input=$(jq -er '.InputDataConfig[0].DataSource.S3DataSource.S3Uri' "$run/job.json")
```

Expect **42 files**: the byte-identical CSV and JSON sidecar plus 20 train and
20 validation images in their original relative paths. The CSV retains the test
rows for split validation and later hash checks. No test images, source annotations,
retrieval cache or unrelated files are staged. Never sync the entire data directory.

## Publish and submit

Build for the training instance, even on an ARM laptop. The `sagemaker` target
inherits the training/evaluation package and adds a `train` executable on `PATH`.
Only this target uses root to write to SageMaker-managed mounts. Its default
command is overridden by SageMaker's `docker run IMAGE train` invocation.

```bash
aws ecr get-login-password | docker login --username AWS --password-stdin "${image%%/*}"
docker buildx build --platform linux/amd64 --provenance=false \
  --target sagemaker --tag "$image" --push .
aws s3 cp "$run/input/" "$input" --recursive --no-follow-symlinks
aws s3 ls "$input" --recursive --summarize
```

Verify the destination and object count. The following command starts paid compute:

```bash
aws sagemaker create-training-job --cli-input-json "file://$run/job.json"
```

## Monitor and verify

```bash
aws sagemaker wait training-job-completed-or-stopped --training-job-name "$job" || \
  echo 'Check the job status and failure reason below.'
aws sagemaker describe-training-job --training-job-name "$job" --output json > "$run/status.json"
jq '{TrainingJobStatus, FailureReason, BillableTimeInSeconds, ModelArtifacts}' "$run/status.json"
aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix "$job/" --since 1h
```

The trainer flushes one JSON line per epoch with `train_loss` and `validation_loss`.
Logs can lag job startup. To stop an active job, run
`aws sagemaker stop-training-job --training-job-name "$job"`. For failures, check
`FailureReason` and stderr, the role and S3 prefix, the ECR image architecture,
and training quota. A stopped job is not a successful run.

| Container path under `/opt/ml`      | Contract                                                                                                                                  |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `input/data/training/`              | File-mode S3 channel with `presence.csv`, `presence.json` and relative image paths                                                        |
| `input/config/hyperparameters.json` | String values for `epochs`, `batch-size`, `learning-rate`, `seed`, `channels`, `height`, `width`; omitted keys use local trainer defaults |
| `model/best.pt`                     | Lowest validation loss, earliest tie; packaged in `model.tar.gz`                                                                          |
| `output/data/run/run.json`          | Complete metrics and provenance in `output.tar.gz`                                                                                        |
| `output/failure`                    | Short error description on training failure; the process exits nonzero                                                                    |

Download only your own trusted artifacts. Check the selected epoch, split counts
and recorded hashes against the original local files without evaluating test.

```bash
jq -e '.TrainingJobStatus == "Completed"' "$run/status.json"
model=$(jq -er .ModelArtifacts.S3ModelArtifacts "$run/status.json")
aws s3 cp "$model" "$run/model.tar.gz"
aws s3 cp "${model%/*}/output.tar.gz" "$run/output.tar.gz"
mkdir "$run/artifacts"
tar -xzf "$run/model.tar.gz" -C "$run/artifacts"
tar -xzf "$run/output.tar.gz" -C "$run/artifacts"
.venv/bin/python - "$run/artifacts" <<'PY'
import json, sys
from pathlib import Path
from thermal_presence.checkpoint import load_checkpoint
from thermal_presence.dataset import sha256_file

root = Path(sys.argv[1])
report = json.loads((root / "run/run.json").read_text())
_, _, checkpoint = load_checkpoint(root / "best.pt")
assert len(report["metrics"]) == 3
assert report["split_sizes_used"] == {"train": 20, "validation": 20}
assert checkpoint["epoch"] == report["best_epoch"]
for key, suffix in [("manifest_sha256", "csv"), ("manifest_metadata_sha256", "json")]:
    assert checkpoint["run"][key] == report[key] == sha256_file(Path(f"data/ltdv2/presence.{suffix}"))
print("Verified validation-selected checkpoint at epoch", checkpoint["epoch"])
PY
```

Keep `job.json`, `status.json` and the downloaded artifacts together in the
ignored run directory. The [evaluator](evaluation.md) and [server](serving.md)
can load `artifacts/best.pt` without conversion. Processing, registration and
hosting are out of scope for this job.

## Cleanup

After the job is terminal and you have retained what you need, remove this
job's `inputs/<job>/` and `outputs/<job>/` objects and its ECR image tag using
the S3 and ECR consoles. Empty the dedicated bucket and repository before deleting
the stack with `aws cloudformation delete-stack --stack-name "$stack"`. Do not
delete other jobs' data or the shared `/aws/sagemaker/TrainingJobs` log group.
Review log retention separately and run `docker logout "${image%%/*}"`.
