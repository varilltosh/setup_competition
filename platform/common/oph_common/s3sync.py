"""Optional copy of final artifacts (policy.onnx, policy.json, parity.md, reports, motions) to S3.
Enabled when S3_BUCKET is set; credentials come from the usual AWS variables or the EC2 instance role."""
import os

from . import config


def enabled():
    return bool(config.S3_BUCKET)


def upload(paths, project_id, sub, log=print):
    if not enabled():
        return []
    import boto3
    s3 = boto3.client("s3")
    done = []
    for p in paths:
        if not os.path.isfile(p):
            continue
        key = "/".join(x for x in (config.S3_PREFIX, project_id, sub, os.path.basename(p)) if x)
        try:
            s3.upload_file(p, config.S3_BUCKET, key)
            done.append(f"s3://{config.S3_BUCKET}/{key}")
        except Exception as e:           # sync is best effort: report, never fail the job
            log(f"S3 upload failed for {p}: {e}")
    if done:
        log(f"S3: uploaded {len(done)} file(s) to s3://{config.S3_BUCKET}/{config.S3_PREFIX}/{project_id}/{sub}/")
    return done
