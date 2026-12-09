"""Build and publish a lab release using only the outputs of this workshop stack."""

import asyncio


import fcntl


import gzip


import hashlib


import io


import json


import os


import re


import stat


import tarfile


import tempfile


import time


from contextlib import closing


from pathlib import Path


import boto3


import httpx


from botocore.config import Config


from botocore.exceptions import ClientError


REGION = "us-west-2"


CLIENT_CONFIG = Config(
    connect_timeout=5, read_timeout=15, retries={"total_max_attempts": 1}
)


def _session():
    session = boto3.Session(region_name=REGION)
    credentials = session.get_credentials()
    if credentials is None or credentials.method not in ("container-role", "iam-role"):
        raise ValueError("Publish from the SageMaker AI execution role of this stack.")
    return session


def load_deployment() -> dict:
    """Use the kernel's exact stack ARN and SageMaker role, never a selected profile."""
    arn = os.environ.get("IDP_STACK_ARN", "")
    if not re.fullmatch(
        r"arn:aws:cloudformation:us-west-2:\d{12}:stack/[A-Za-z0-9-]+/[a-f0-9-]+",
        arn,
    ):
        raise ValueError(
            "The kernel has no workshop stack ARN. Restart the JupyterLab space."
        )
    session = _session()
    with closing(session.client("sts", config=CLIENT_CONFIG)) as client:
        account = client.get_caller_identity()["Account"]
    if arn.split(":")[4] != account:
        raise ValueError("The workshop stack belongs to another account.")
    with closing(session.client("cloudformation", config=CLIENT_CONFIG)) as client:
        stack = client.describe_stacks(StackName=arn)["Stacks"][0]
    outputs = {item["OutputKey"]: item["OutputValue"] for item in stack["Outputs"]}
    parameters = {
        item["ParameterKey"]: item["ParameterValue"] for item in stack["Parameters"]
    }
    if (
        stack["StackId"] != arn
        or stack["StackStatus"] not in ("CREATE_COMPLETE", "UPDATE_COMPLETE")
        or parameters.get("EnableParticipantRuntime") != "true"
    ):
        raise ValueError(
            "The application runtime of this stack is not ready for publication."
        )
    target = {
        "stack_id": arn,
        "account": account,
        "region": REGION,
        "bucket": outputs["ParticipantArtifactBucket"],
        "instance_id": outputs["AppInstanceId"],
        "document": outputs["ParticipantPublishDocument"],
        "latency_document": outputs.get("ParticipantLatencyDocument", ""),
        "domain": outputs["CloudFrontDomainName"],
        "requirements_sha256": outputs["RuntimeRequirementsSha256"],
    }
    _target(target)
    return target


def _target(target: dict) -> None:
    patterns = {
        "account": r"\d{12}",
        "bucket": r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]",
        "instance_id": r"i-[a-f0-9]{17}",
        "document": r"[A-Za-z0-9_.-]{3,128}",
        "latency_document": r"[A-Za-z0-9_.-]{3,128}",
        "domain": r"[a-z0-9]+\.cloudfront\.net",
        "requirements_sha256": r"[a-f0-9]{64}",
    }
    if (
        target.get("region") != REGION
        or any(
            not isinstance(target.get(key), str)
            or not re.fullmatch(pattern, target[key])
            for key, pattern in patterns.items()
        )
        or not target.get("stack_id", "").startswith(
            f"arn:aws:cloudformation:{REGION}:{target.get('account')}:stack/"
        )
    ):
        raise ValueError("The publication target of this stack is invalid.")


def _root(root: Path) -> Path:
    if root.is_symlink():
        raise ValueError("The workshop folder must not be a symlink.")
    return root.resolve(strict=True)


def _read_file(path: Path, limit: int) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Release inputs must be regular files.")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Release input exceeds its size limit.")
    return data


def _write_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write((json.dumps(value) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def build_release(
    root: Path, target: dict, *, lab: int = 1, parent_release: dict | None = None
) -> dict:
    """Package this workshop for the existing immutable EC2 publisher."""
    from idp_agents.contracts import (
        DocumentEvidence,
        ExtractionPlanV2,
        ExportV1,
        FieldSelection,
    )
    from idp_agents.extraction import candidate_catalog, finalize_export
    from idp_agents.planning import validate_plan

    _target(target)
    if type(lab) is not int or lab not in (1, 2):
        raise ValueError("Publish the reviewed planning or extraction release")
    if (lab == 1 and parent_release is not None) or (
        lab == 2 and parent_release is None
    ):
        raise ValueError("Only extraction requires a frozen planning parent release")
    root = _root(root)
    output = root / "outputs" / "releases"
    if any(path.is_symlink() for path in (root / "outputs", output)):
        raise ValueError("Release output directories must not be symlinks.")
    lockfile = root / "localzone/requirements.lock"
    if (
        lockfile.parent.is_symlink()
        or hashlib.sha256(_read_file(lockfile, 1024 * 1024)).hexdigest()
        != target["requirements_sha256"]
    ):
        raise ValueError(
            "EC2 dependency lock differs. Update the provisioned runtime first."
        )
    # Archive names stay fixed for the EC2 runtime; only workspace sources moved.
    sources_map = {
        name: "localzone/" + name
        for name in (
            "app/__init__.py",
            "app/cli.py",
            "app/deployment_runtime.py",
            "app/idp_inference.py",
            "app/lab1_agent.py",
            "app/lab1_tools.py",
            "app/lab1_planning.py",
            "frontend/index.html",
            "frontend/app.js",
            "frontend/style.css",
        )
    }
    sources_map.update(
        {
            "app/samples/invoice-ocr.pdf": "labs/invoices/invoice-ocr.pdf",
            "app/skills/pdf/SKILL.md": "support/idp_agents/skills/pdf/SKILL.md",
            "app/idp_agents/skills/pdf/SKILL.md": "support/idp_agents/skills/pdf/SKILL.md",
            "app/checkpoints/evidence.json": "outputs/lab1-evidence.json",
            "app/checkpoints/plan.json": "outputs/lab1-validated-plan.json",
        }
    )
    if lab == 2:
        # Participants write the extraction controller in Lab 2, after the planning release.
        sources_map["app/lab2_extraction.py"] = "localzone/app/lab2_extraction.py"
        # The release evaluation travels with the extraction archive it qualified.
        sources_map["app/checkpoints/evaluation.json"] = (
            "outputs/lab2-release-evaluation.json"
        )
    # One installed package, with no runtime install or arbitrary input files.
    for path in sorted((root / "support/idp_agents").glob("*.py")):
        sources_map["app/idp_agents/" + path.name] = path.relative_to(root).as_posix()
    sources = {}
    for name, source in sources_map.items():
        path = root / source
        if any(
            item.is_symlink()
            for item in (path, *path.parents)
            if item.is_relative_to(root)
        ):
            raise ValueError("Release sources must not contain symlinks")
        data = _read_file(path, 5 * 1024 * 1024)
        if name.endswith(".py"):
            compile(data, name, "exec")
        sources[name] = data
    evidence = DocumentEvidence.model_validate_json(
        sources["app/checkpoints/evidence.json"]
    )
    plan = ExtractionPlanV2.model_validate_json(sources["app/checkpoints/plan.json"])
    validate_plan(plan, evidence, require_validated=True)
    if (
        hashlib.sha256(sources["app/samples/invoice-ocr.pdf"]).hexdigest()
        != plan.document_sha256
    ):
        raise ValueError("Validated plan belongs to a different invoice")
    files = {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}
    identities = {
        "document_sha256": plan.document_sha256,
        "evidence_hash": plan.evidence_hash,
        "plan_id": plan.plan_id,
        "operation_id": plan.operation_id,
    }
    owners = [(1, ("lab1_tools", "lab1_agent", "lab1_planning"))]
    if lab == 2:
        owners.append((2, ("lab2_extraction",)))
    for owner, modules in owners:
        receipt = json.loads(
            _read_file(root / f"outputs/lab{owner}-execution-mode.json", 65536)
        )
        if (
            receipt.get("mode") != "live-strands"
            or receipt.get("status") != "validated"
            or any(receipt.get(key) != value for key, value in identities.items())
            or receipt.get("module_sha256")
            != {name: files[f"app/{name}.py"] for name in modules}
        ):
            raise ValueError(
                f"Lab {owner} live receipt does not match tested modules and checkpoint"
            )
        if owner == 2:
            export_path = root / "outputs/lab2-validated-invoice.json"
            export_data = _read_file(export_path, 5 * 1024 * 1024)
            exported = ExportV1.model_validate_json(export_data)
            selection = FieldSelection.model_validate(
                {
                    role + "_id": cid
                    for role, cid in exported.selected_candidate_ids.items()
                }
            )
            expected_export = finalize_export(
                plan,
                evidence,
                candidate_catalog(plan, evidence),
                selection,
                reviewed_evidence_hash=plan.evidence_hash,
            )
            if (
                any(
                    getattr(exported, key) != value for key, value in identities.items()
                )
                or receipt.get("export_sha256")
                != hashlib.sha256(export_data).hexdigest()
                or exported.values != expected_export.values
                or exported.validations != expected_export.validations
            ):
                raise ValueError(
                    "Lab 2 live receipt does not match its accepted export"
                )
            evaluation = json.loads(sources["app/checkpoints/evaluation.json"])
            cases = root / "labs/evaluation/cases.json"
            if (
                evaluation.get("schema") != "idp-release-evaluation-report-v1"
                or evaluation.get("criterion_met") is not True
                or evaluation.get("evaluation_sha256")
                != hashlib.sha256(_read_file(cases, 1024 * 1024)).hexdigest()
            ):
                failing = [
                    case.get("id")
                    for case in evaluation.get("cases", [])
                    if not case.get("evaluators", {})
                    .get(evaluation.get("criterion"), {})
                    .get("passed")
                ]
                raise ValueError(
                    "The release evaluation does not meet the release criterion: "
                    + (
                        ", ".join(map(str, failing))
                        or "report or evaluation set changed"
                    )
                )
    if parent_release is not None:
        parent = _release(root, target, parent_release)
        with tarfile.open(parent, "r:gz") as archive:
            parent_manifest = json.load(archive.extractfile("release.json"))
        if (
            parent_manifest.get("capability") != "planning"
            or parent_manifest.get("lab") != 1
            or parent_manifest.get("parent_release_sha256") is not None
            or any(
                parent_manifest["files"].get(name) != files[name]
                for name in (
                    "app/checkpoints/evidence.json",
                    "app/checkpoints/plan.json",
                    "app/samples/invoice-ocr.pdf",
                    "app/lab1_agent.py",
                    "app/lab1_tools.py",
                    "app/lab1_planning.py",
                )
            )
        ):
            raise ValueError(
                "Extraction must extend the frozen planning checkpoint and modules"
            )
    manifest = {
        "lab": lab,
        "capability": "planning" if lab == 1 else "extraction",
        "parent_release_sha256": parent_release["sha256"] if parent_release else None,
        "requirements_sha256": target["requirements_sha256"],
        "cloudfront_domain": target["domain"],
        "code_sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest(),
        "files": files,
        "skills": {"pdf": files["app/skills/pdf/SKILL.md"]},
    }
    sources["release.json"] = (json.dumps(manifest, sort_keys=True) + "\n").encode()
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name, data in sorted(sources.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                entry.mode = 0o644
                archive.addfile(entry, io.BytesIO(data))
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = output / f"{digest}.tar.gz"
    try:
        descriptor = os.open(
            path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
        )
    except FileExistsError:
        if path.is_symlink() or _read_file(path, 64 * 1024 * 1024) != data:
            raise ValueError("The existing release archive needs review.") from None
    else:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    receipt = {
        "path": str(path),
        "sha256": digest,
        "bytes": len(data),
        "files": list(sources),
        "code_sha256": manifest["code_sha256"],
        "lab": lab,
        "capability": manifest["capability"],
        "parent_release_sha256": manifest["parent_release_sha256"],
        "target": target,
    }
    build_record = path.with_suffix(".build.json")
    if build_record.is_symlink():
        raise ValueError("Build records must not be symlinks")
    if build_record.exists() and json.loads(_read_file(build_record, 65536)) != receipt:
        raise ValueError("The immutable release already belongs to another target")
    _write_json(build_record, receipt)
    _write_json(root / f"outputs/lab{lab}-bundle-receipt.json", receipt)
    return receipt


def _release(root: Path, target: dict, release: dict) -> Path:
    _target(target)
    if not isinstance(release.get("sha256"), str) or not re.fullmatch(
        "[a-f0-9]{64}", release["sha256"]
    ):
        raise ValueError("A reviewed release checksum is required.")
    path = _root(root) / "outputs" / "releases" / f"{release['sha256']}.tar.gz"
    build_record = path.with_suffix(".build.json")
    if (
        path.parent.is_symlink()
        or path.parent.parent.is_symlink()
        or build_record.is_symlink()
        or json.loads(_read_file(build_record, 65536)) != release
        or release.get("target") != target
    ):
        raise ValueError("The frozen release belongs to another target")
    if (
        path.parent.is_symlink()
        or path.parent.parent.is_symlink()
        or path.is_symlink()
        or Path(release["path"]) != path
        or path.stat().st_size > 64 * 1024 * 1024
        or hashlib.sha256(_read_file(path, 64 * 1024 * 1024)).hexdigest()
        != release["sha256"]
    ):
        raise ValueError("The reviewed release has changed. Build and review it again.")
    return path


def verify_target(target: dict) -> dict:
    """Verify the running application instance of this stack in the Los Angeles Local Zone."""
    from idp_agents.aws_edge import verify_local_zone_instance

    _target(target)
    with closing(_session().client("ec2", config=CLIENT_CONFIG)) as ec2:
        placement = verify_local_zone_instance(ec2, target["instance_id"])
    if (
        not placement["zone"].startswith("us-west-2-lax-")
        or placement["state"] != "running"
    ):
        raise ValueError(
            "The application instance in the Los Angeles Local Zone is not running"
        )
    return placement


def load_release(root: Path, target: dict, *, lab: int) -> dict:
    """Load and verify an existing immutable archive without rebuilding it."""
    if type(lab) is not int or lab not in (1, 2):
        raise ValueError("Expected the planning or extraction package owner")
    receipt = json.loads(
        _read_file(_root(root) / f"outputs/lab{lab}-bundle-receipt.json", 65536)
    )
    _release(root, target, receipt)
    if receipt.get("lab") != lab or receipt.get("capability") != (
        "planning" if lab == 1 else "extraction"
    ):
        raise ValueError("The frozen archive has a different capability")
    return receipt


def publish_release(
    root: Path, target: dict, release: dict, *, retry_failed: bool = False
) -> dict:
    """Upload and submit once. An uncertain submission stops for a manual check."""
    path = _release(root, target, release)
    record_path = path.with_suffix(".publication.json")
    lock_path = path.with_suffix(".publication.lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if record_path.is_symlink():
            raise ValueError("Publication records must not be symlinks.")
        if record_path.exists():
            record = json.loads(_read_file(record_path, 4096))
            if record["stack_id"] != target["stack_id"]:
                raise ValueError("This release belongs to another stack.")
            if record.get("command_id"):
                if not retry_failed:
                    return record
                receipt = verify_publication(root, target, release)
                if receipt["status"] not in ("Failed", "Cancelled", "TimedOut"):
                    return record
                prior = record.get("prior_commands", []) + [receipt]
            else:
                raise RuntimeError(
                    "A previous submission has an uncertain outcome. Check its command in "
                    "Systems Manager Run Command before resubmitting."
                )
        else:
            prior = []
        session = _session()
        with closing(session.client("sts", config=CLIENT_CONFIG)) as client:
            if client.get_caller_identity()["Account"] != target["account"]:
                raise ValueError("Current credentials belong to another account.")
        with closing(session.client("s3", config=CLIENT_CONFIG)) as client:
            client.put_object(
                Bucket=target["bucket"],
                Key=f"releases/{release['sha256']}.tar.gz",
                Body=_read_file(path, 64 * 1024 * 1024),
                ContentType="application/gzip",
                ServerSideEncryption="AES256",
                ChecksumAlgorithm="SHA256",
            )
        record = {
            "stack_id": target["stack_id"],
            "release_sha256": release["sha256"],
            "status": "submission_pending",
            "prior_commands": prior,
        }
        _write_json(record_path, record)
        with closing(session.client("ssm", config=CLIENT_CONFIG)) as client:
            response = client.send_command(
                InstanceIds=[target["instance_id"]],
                DocumentName=target["document"],
                Parameters={"ReleaseSha256": [release["sha256"]]},
                TimeoutSeconds=300,
            )
        record.update(command_id=response["Command"]["CommandId"], status="submitted")
        _write_json(record_path, record)
        return record


def verify_publication(root: Path, target: dict, release: dict) -> dict:
    """Inspect the recorded command; never upload or start another deployment."""
    path = _release(root, target, release)
    with tarfile.open(path, "r:gz") as archive:
        manifest = json.load(archive.extractfile("release.json"))
    record = json.loads(_read_file(path.with_suffix(".publication.json"), 4096))
    if (
        record.get("stack_id") != target["stack_id"]
        or record.get("release_sha256") != release["sha256"]
        or not re.fullmatch("[a-f0-9-]{36}", record.get("command_id", ""))
    ):
        raise ValueError("No matching recorded publication is available.")
    session = _session()
    with closing(session.client("ssm", config=CLIENT_CONFIG)) as client:
        try:
            response = client.get_command_invocation(
                CommandId=record["command_id"], InstanceId=target["instance_id"]
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "InvocationDoesNotExist":
                raise
            response = {"Status": "Pending"}
    status = response["Status"]
    if status == "Success":
        try:
            activated = json.loads(
                response["StandardOutputContent"].strip().splitlines()[-1]
            )
        except (ValueError, IndexError):
            raise ValueError(
                "Publisher success has no valid activation receipt."
            ) from None
        if (
            activated.get("status") != "active"
            or activated.get("lab") != manifest["lab"]
            or activated.get("release_sha256") != release["sha256"]
        ):
            raise ValueError("Publisher receipt does not match the reviewed release.")
    receipt = {
        "status": status,
        "command_id": record["command_id"],
        "release_sha256": release["sha256"],
        "cloudfront_url": f"https://{target['domain']}/",
        "lab": manifest["lab"],
    }
    record["last_observation"] = receipt
    _write_json(path.with_suffix(".publication.json"), record)
    return receipt


def measure_local_zone_latency(target: dict, requests: int = 10) -> dict:
    """Run the latency measurement on the application instance through Run Command."""
    from idp_agents.latency import MAX_REQUESTS, check_result

    _target(target)
    if type(requests) is not int or not 1 <= requests <= MAX_REQUESTS:
        raise ValueError(f"Measure between 1 and {MAX_REQUESTS} requests")
    with closing(_session().client("ssm", config=CLIENT_CONFIG)) as client:
        command = client.send_command(
            InstanceIds=[target["instance_id"]],
            DocumentName=target["latency_document"],
            Parameters={"Requests": [str(requests)]},
            TimeoutSeconds=60,
        )["Command"]["CommandId"]
        deadline = time.monotonic() + 240
        while True:
            time.sleep(3)
            try:
                response = client.get_command_invocation(
                    CommandId=command, InstanceId=target["instance_id"]
                )
            except ClientError as exc:
                if exc.response["Error"]["Code"] != "InvocationDoesNotExist":
                    raise
                response = {"Status": "Pending"}
            if response["Status"] not in ("Pending", "InProgress", "Delayed"):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Run Command {command} is still running")
    if response["Status"] != "Success":
        raise RuntimeError(
            f"Run Command {command} ended with status {response['Status']}: "
            + response.get("StandardErrorContent", "")[-500:]
        )
    try:
        result = json.loads(response["StandardOutputContent"].strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ValueError(f"Run Command {command} returned no measurement") from None
    return {**check_result(result, "LocalZone", requests), "command_id": command}


def put_latency_metrics(target: dict, metric_data: list[dict]) -> dict:
    """Publish the latency samples to the workshop namespace in CloudWatch."""
    from idp_agents.latency import NAMESPACE

    _target(target)
    with closing(_session().client("cloudwatch", config=CLIENT_CONFIG)) as client:
        response = client.put_metric_data(Namespace=NAMESPACE, MetricData=metric_data)
    return {
        "namespace": NAMESPACE,
        "data_points": len(metric_data),
        "request_id": response["ResponseMetadata"]["RequestId"],
    }


def load_browser_login(target: dict) -> dict:
    """Read only the generated browser login of this workshop stack."""
    if load_deployment() != target:
        raise ValueError("Reload the deployment before retrieving its login.")
    session = _session()
    with closing(session.client("cloudformation", config=CLIENT_CONFIG)) as client:
        stack = client.describe_stacks(StackName=target["stack_id"])["Stacks"][0]
    outputs = {item["OutputKey"]: item["OutputValue"] for item in stack["Outputs"]}
    prefix = f"arn:aws:secretsmanager:{REGION}:{target['account']}:secret:"
    references = {
        "username": outputs.get("BasicAuthUsernameSecretArn", ""),
        "password": outputs.get("BasicAuthPasswordSecretArn", ""),
    }
    if stack["StackId"] != target["stack_id"] or any(
        not reference.startswith(prefix) for reference in references.values()
    ):
        raise ValueError("This stack has no valid browser login secrets.")
    login = {}
    try:
        with closing(session.client("secretsmanager", config=CLIENT_CONFIG)) as client:
            for name, reference in references.items():
                value = client.get_secret_value(SecretId=reference).get(
                    "SecretString", ""
                )
                length = 12 if name == "username" else 32
                if not isinstance(value, str) or not re.fullmatch(
                    f"[A-Za-z0-9]{{{length}}}", value
                ):
                    raise ValueError("The browser login of this stack is invalid.")
                login[name] = value
    except ClientError:
        raise RuntimeError(
            "The workshop login could not be retrieved. Apply the updated participant "
            "template to grant this Studio role access to its two browser-login secrets."
        ) from None
    return login


def verify_deployed_agent(root: Path, target: dict, release: dict, login: dict) -> dict:
    """Check the current CloudFront release and API without running inference."""
    path = _release(root, target, release)
    with tarfile.open(path, "r:gz") as archive:
        manifest = json.load(archive.extractfile("release.json"))
    observed = {}
    artifacts = {
        "": "frontend/index.html",
        "app.js": "frontend/app.js",
        "style.css": "frontend/style.css",
        "api/invoices/sample-b/pdf": "app/samples/invoice-ocr.pdf",
    }
    with httpx.Client(
        auth=httpx.BasicAuth(login["username"], login["password"]),
        timeout=15,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        for route in ("deployment.json", "api/health"):
            with client.stream(
                "GET", f"https://{target['domain']}/{route}"
            ) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes():
                    if len(data) + len(chunk) > 65536:
                        raise ValueError(
                            "Deployment verification response exceeds its limit."
                        )
                    data.extend(chunk)
                observed[route] = json.loads(data)
        deployment, health = observed["deployment.json"], observed["api/health"]
        expected_release = release
        extraction_active = (
            manifest["capability"] == "planning"
            and deployment.get("lab") == 2
            and health.get("lab") == 2
            and health.get("capability") == "extraction"
            and health.get("parent_release_sha256") == release["sha256"]
        )
        if extraction_active:
            expected_release = load_release(root, target, lab=2)
            with tarfile.open(expected_release["path"], "r:gz") as archive:
                manifest = json.load(archive.extractfile("release.json"))
        for route, name in artifacts.items():
            digest = hashlib.sha256()
            size = 0
            with client.stream(
                "GET", f"https://{target['domain']}/{route}"
            ) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 5 * 1024 * 1024:
                        raise ValueError("Deployed artifact exceeds its release limit.")
                    digest.update(chunk)
            if digest.hexdigest() != manifest["files"][name]:
                raise ValueError(
                    "The deployed frontend or source PDF differs from the reviewed release."
                )
    if (
        deployment.get("status") != "active"
        or deployment.get("release_sha256") != expected_release["sha256"]
        or deployment.get("lab") != manifest["lab"]
        or health.get("status") != "ready"
        or health.get("lab") != manifest["lab"]
        or health.get("code_sha256") != manifest["code_sha256"]
        or health.get("release_sha256") != expected_release["sha256"]
        or health.get("capability") != manifest["capability"]
        or health.get("parent_release_sha256") != manifest["parent_release_sha256"]
        or health.get("skills", {}) != manifest.get("skills", {})
    ):
        raise ValueError(
            "CloudFront is not serving the reviewed agent and skill release."
        )
    if extraction_active:
        from idp_agents.progress import ParticipantActionRequired

        raise ParticipantActionRequired(
            "The extraction release is already active. Section 2.2 verifies planning "
            "before extraction deployment. Continue with section 3.2 to verify the "
            "extraction release.",
            application_url=f"https://{target['domain']}/",
            application_login=login,
        )
    receipt = {
        "lab": manifest["lab"],
        "release_sha256": release["sha256"],
        "code_sha256": manifest["code_sha256"],
        "skills": manifest.get("skills", {}),
        "capability": manifest["capability"],
        "parent_release_sha256": manifest["parent_release_sha256"],
        "artifacts_verified": {
            name: manifest["files"][name] for name in artifacts.values()
        },
        "inference_tested": False,
    }
    _write_json(
        _root(root) / "outputs/releases" / f"{release['sha256']}.verified.json",
        receipt,
    )
    return receipt


def verify_deployed_run(
    root: Path,
    target: dict,
    release: dict,
    login: dict,
    *,
    operation=None,
    planning_run=None,
    expected_run_id=None,
    cycle_id=None,
    require_current_release=False,
    require_verified_planning=False,
) -> dict:
    """Observe a completed live invocation. Never start or retry an agent."""
    from idp_agents.artifacts import atomic_json
    from idp_agents.contracts import (
        DocumentEvidence,
        ExtractionPlanV2,
        ExportV1,
        FieldSelection,
    )
    from idp_agents.extraction import candidate_catalog, finalize_export
    from idp_agents.planning import validate_plan

    if type(require_current_release) is not bool or (
        require_current_release and operation != "planning"
    ):
        raise ValueError("Current-release verification requires a planning operation")
    if type(require_verified_planning) is not bool or (
        require_verified_planning and operation != "extraction"
    ):
        raise ValueError("Verified-planning verification requires extraction")
    if require_verified_planning:
        if planning_run is None:
            from idp_agents.progress import ParticipantActionRequired

            raise ParticipantActionRequired(
                "Complete 3.2 Verify the completed planning invocation first. "
                "If planning has not run, choose Run planning agent in the "
                "application, wait for acceptance, then rerun section 3.2. "
                "Return here after verification succeeds.",
                application_url=f"https://{target['domain']}/",
                application_login=login,
            )
        planning_cycle = (
            planning_run.get("cycle_id") if isinstance(planning_run, dict) else None
        )
        if not isinstance(planning_cycle, str) or not re.fullmatch(
            "[a-f0-9]{32}", planning_cycle
        ):
            raise ValueError("Recorded planning invocation has an invalid cycle")
        if cycle_id is not None and cycle_id != planning_cycle:
            raise ValueError("Recorded planning invocation belongs to another cycle")
        cycle_id = planning_cycle
    with tarfile.open(_release(root, target, release), "r:gz") as archive:
        manifest = json.load(archive.extractfile("release.json"))
        frozen = ExtractionPlanV2.model_validate_json(
            archive.extractfile("app/checkpoints/plan.json").read()
        )
        frozen_evidence = DocumentEvidence.model_validate_json(
            archive.extractfile("app/checkpoints/evidence.json").read()
        )
    if operation is not None and (
        operation not in {"planning", "extraction"}
        or (operation == "extraction" and manifest["capability"] != "extraction")
    ):
        raise ValueError("Operation is outside the reviewed release capability")
    with httpx.Client(
        auth=httpx.BasicAuth(login["username"], login["password"]),
        timeout=15,
        follow_redirects=False,
        trust_env=False,
    ) as client:

        def read(path):
            with client.stream("GET", f"https://{target['domain']}/{path}") as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes():
                    if len(data) + len(chunk) > 5 * 1024 * 1024:
                        raise ValueError("Invocation receipt exceeds its bounded size")
                    data.extend(chunk)
            return json.loads(data)

        if operation is None:
            run = read("api/run")
        else:
            from idp_agents.progress import ParticipantActionRequired

            if expected_run_id is None:
                workflow = read("api/workflow")
                if (
                    workflow.get("release_sha256") != release["sha256"]
                    or workflow.get("capability") != manifest["capability"]
                    or workflow.get("parent_release_sha256")
                    != manifest["parent_release_sha256"]
                ):
                    raise ValueError("Workflow does not match the reviewed release")
                if cycle_id is not None and workflow.get("cycle_id") != cycle_id:
                    raise ParticipantActionRequired(
                        "The application has started a new cycle. Verify its planning "
                        "and extraction in Lab 3, then save the new baseline.",
                        application_url=f"https://{target['domain']}/",
                        application_login=login,
                    )
                cycle_id = workflow.get("cycle_id")
                reference = workflow.get(operation)
                if reference is None:
                    raise ParticipantActionRequired(
                        f"Run the {operation} agent in the application and wait for "
                        "acceptance. Then return to this notebook and rerun this cell.",
                        application_url=f"https://{target['domain']}/",
                        application_login=login,
                    )
                if (
                    not isinstance(reference, dict)
                    or set(reference) != {"release_sha256", "run_id"}
                    or not isinstance(cycle_id, str)
                    or not re.fullmatch("[a-f0-9]{32}", cycle_id)
                ):
                    raise ValueError("Invalid workflow invocation reference")
                if reference.get("release_sha256") != release["sha256"]:
                    if require_current_release:
                        raise ParticipantActionRequired(
                            "An earlier planning checkpoint is present. In the "
                            "application, choose Restart invoice workflow, then "
                            "Run planning agent. Wait for acceptance, then rerun "
                            "this cell.",
                            application_url=f"https://{target['domain']}/",
                            application_login=login,
                        )
                    if (
                        operation != "planning"
                        or reference.get("release_sha256")
                        != manifest["parent_release_sha256"]
                    ):
                        raise ValueError("Invocation belongs to a different release")
                    parent_sha = reference["release_sha256"]
                    parent_release = json.loads(
                        _read_file(
                            _root(root)
                            / "outputs/releases"
                            / f"{parent_sha}.tar.build.json",
                            65536,
                        )
                    )
                    with tarfile.open(
                        _release(root, target, parent_release), "r:gz"
                    ) as archive:
                        parent_manifest = json.load(archive.extractfile("release.json"))
                    if parent_manifest["capability"] != "planning" or any(
                        parent_manifest["files"][name] != manifest["files"][name]
                        for name in (
                            "app/samples/invoice-ocr.pdf",
                            "app/lab1_agent.py",
                            "app/lab1_tools.py",
                            "app/lab1_planning.py",
                        )
                    ):
                        raise ValueError(
                            "Planning origin differs from the reviewed parent"
                        )
                    return verify_deployed_run(
                        root,
                        target,
                        parent_release,
                        login,
                        operation="planning",
                        expected_run_id=reference.get("run_id"),
                        cycle_id=cycle_id,
                    )
                expected_run_id = reference.get("run_id")
            if not isinstance(expected_run_id, str) or not re.fullmatch(
                "[a-f0-9]{32}", expected_run_id
            ):
                raise ValueError("Invalid expected invocation identity")
            run = read(f"api/releases/{release['sha256']}/runs/{expected_run_id}")
            if run.get("run_id") != expected_run_id:
                raise ValueError(
                    "Invocation identity differs from the requested receipt"
                )
            if (
                not isinstance(run.get("cycle_id"), str)
                or not re.fullmatch("[a-f0-9]{32}", run["cycle_id"])
                or (cycle_id is not None and run["cycle_id"] != cycle_id)
                or run.get("operation") != operation
            ):
                raise ValueError(
                    "Invocation operation or cycle differs from its handoff"
                )
            if run.get("status") == "running":
                raise ParticipantActionRequired(
                    f"The {operation} agent is still running. Wait for acceptance. "
                    "Then return to this notebook and rerun this cell.",
                    application_url=f"https://{target['domain']}/",
                    application_login=login,
                )
    if any(
        run.get(name) != expected
        for name, expected in {
            "release_sha256": release["sha256"],
            "code_sha256": manifest["code_sha256"],
            "capability": manifest["capability"],
            "parent_release_sha256": manifest["parent_release_sha256"],
        }.items()
    ):
        raise ValueError(
            "The application receipt does not match the reviewed release. "
            "Rerun Verify the active release before testing this invocation."
        )
    if run.get("status") == "idle" and manifest["capability"] == "planning":
        from idp_agents.progress import ParticipantActionRequired

        raise ParticipantActionRequired(
            "Planning has not started. Open the application link from section 2.2, "
            "choose Run planning agent, wait for Reading plan accepted, "
            "then rerun this cell."
        )
    if run.get("status") != "complete":
        instruction = {
            "idle": (
                "No invocation has started. Open the application, choose Run agent, "
                "wait for completion, then rerun this verification cell."
            ),
            "running": (
                "The invocation is still running. Wait for completion in the "
                "application, then rerun this verification cell."
            ),
        }.get(
            run.get("status"),
            "The invocation did not complete successfully. Inspect the application's "
            "status and explanation, resolve the cause, then choose Run agent again. "
            "Wait for completion before rerunning this verification cell.",
        )
        raise ValueError(instruction)
    if run.get("mode") != "live-strands" or not re.fullmatch(
        r"[a-f0-9]{32}", run.get("run_id", "")
    ):
        raise ValueError("No completed live invocation for the reviewed release")
    evidence = DocumentEvidence.model_validate(run["evidence"])
    plan = ExtractionPlanV2.model_validate(run["plan"])
    validate_plan(plan, evidence, require_validated=True)
    identities = {
        name: getattr(plan, name)
        for name in ("document_sha256", "evidence_hash", "plan_id", "operation_id")
    }
    if (
        any(run.get(name) != value for name, value in identities.items())
        or plan.document_sha256 != manifest["files"]["app/samples/invoice-ocr.pdf"]
    ):
        raise ValueError("Invocation and source-bound checkpoint identities differ")
    if (operation or manifest["capability"]) == "planning":
        if (
            run.get("export") is not None
            or plan.plan_id == frozen.plan_id
            or plan.operation_id == frozen.operation_id
        ):
            raise ValueError(
                "Planning must create a fresh checkpoint before extraction"
            )
        successful = [
            event.get("detail", "")
            for event in run.get("events", [])
            if event.get("outcome") == "success"
        ]
        if not all(
            any(detail in event for event in successful)
            for detail in (
                "PDF skill activated",
                "inspect_invoice: completed",
                "probe_invoice_page: completed",
            )
        ):
            raise ValueError(
                "Planning lacks successful PDF skill and tool observations"
            )
    else:
        if operation is None:
            if plan != frozen or evidence != frozen_evidence:
                raise ValueError("Extraction did not preserve its frozen checkpoint")
        else:
            origin = run.get("planning_origin")
            if not isinstance(origin, dict) or set(origin) != {
                "release_sha256",
                "run_id",
            }:
                raise ValueError("Extraction requires a planning origin")
            origin_sha = origin["release_sha256"]
            if origin_sha not in {release["sha256"], manifest["parent_release_sha256"]}:
                raise ValueError(
                    "Planning origin is outside the reviewed package relationship"
                )
            if origin_sha == release["sha256"]:
                origin_release, origin_manifest = release, manifest
            else:
                origin_release = json.loads(
                    _read_file(
                        _root(root)
                        / "outputs/releases"
                        / f"{origin_sha}.tar.build.json",
                        65536,
                    )
                )
                with tarfile.open(
                    _release(root, target, origin_release), "r:gz"
                ) as archive:
                    origin_manifest = json.load(archive.extractfile("release.json"))
                if origin_manifest["capability"] != "planning":
                    raise ValueError("Extraction parent must be a planning release")
            if any(
                origin_manifest["files"][name] != manifest["files"][name]
                for name in (
                    "app/samples/invoice-ocr.pdf",
                    "app/lab1_agent.py",
                    "app/lab1_tools.py",
                    "app/lab1_planning.py",
                )
            ):
                raise ValueError(
                    "Planning origin differs from the reviewed planner or source"
                )
            verified_planning = verify_deployed_run(
                root,
                target,
                origin_release,
                login,
                operation="planning",
                expected_run_id=origin["run_id"],
                cycle_id=run["cycle_id"],
            )
            if planning_run is not None and verified_planning != planning_run:
                raise ValueError(
                    "Extraction does not reference the recorded planning invocation"
                )
            origin_snapshot = json.loads(
                _read_file(
                    _root(root) / verified_planning["snapshot_path"], 5 * 1024 * 1024
                )
            )
            if (
                plan.model_dump(mode="json") != origin_snapshot["plan"]
                or evidence.model_dump(mode="json") != origin_snapshot["evidence"]
            ):
                raise ValueError(
                    "Extraction substituted its accepted runtime checkpoint"
                )
        expected = finalize_export(
            plan,
            evidence,
            candidate_catalog(plan, evidence),
            FieldSelection.model_validate(run["selection"]),
            reviewed_evidence_hash=plan.evidence_hash,
        )
        if ExportV1.model_validate(run["export"]) != expected:
            raise ValueError("Remote export differs from independent acceptance checks")
    snapshot = _root(root) / (
        f"outputs/invocations/{release['sha256']}/{run['run_id']}.json"
        if operation is not None
        else f"outputs/lab3-{manifest['capability']}-run.json"
    )
    if any(
        path.is_symlink()
        for path in (snapshot, *snapshot.parents)
        if path != _root(root).parent
    ):
        raise ValueError("Invocation snapshots must not be symlinks")
    if operation is not None and snapshot.exists():
        if json.loads(_read_file(snapshot, 5 * 1024 * 1024)) != run:
            raise ValueError("The immutable invocation snapshot has changed")
    else:
        atomic_json(snapshot, run)
    receipt = {
        "run_id": run["run_id"],
        **identities,
        "release_sha256": release["sha256"],
        "capability": manifest["capability"],
        "parent_release_sha256": manifest["parent_release_sha256"],
        "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "live_inference_verified": True,
    }
    if operation is not None:
        receipt.update(
            operation=operation,
            cycle_id=run["cycle_id"],
            snapshot_path=snapshot.relative_to(_root(root)).as_posix(),
        )
        if operation == "extraction":
            receipt["planning_origin"] = run["planning_origin"]
    return receipt


def load_run_snapshot(root: Path, receipt: dict) -> dict:
    """Load only the bounded, immutable invocation identified by a verified receipt."""
    if any(
        not isinstance(receipt.get(key), str) or not re.fullmatch(pattern, receipt[key])
        for key, pattern in (
            ("release_sha256", "[a-f0-9]{64}"),
            ("run_id", "[a-f0-9]{32}"),
        )
    ):
        raise ValueError("Invalid snapshot identity")
    relative = (
        f"outputs/invocations/{receipt['release_sha256']}/{receipt['run_id']}.json"
    )
    if receipt.get("snapshot_path") != relative:
        raise ValueError("Snapshot path differs from its invocation identity")
    path = _root(root) / relative
    if any(p.is_symlink() for p in (path, *path.parents) if p != _root(root).parent):
        raise ValueError("Unsafe invocation snapshot path")
    data = _read_file(path, 5 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != receipt["snapshot_sha256"]:
        raise ValueError("Invocation snapshot has changed")
    run = json.loads(data)
    if any(
        run.get(key) != receipt[key]
        for key in (
            "release_sha256",
            "run_id",
            "cycle_id",
            "operation",
            "document_sha256",
            "evidence_hash",
            "plan_id",
            "operation_id",
        )
    ):
        raise ValueError("Snapshot differs from the verified invocation receipt")
    return run


def prepare_deployed_workflow(
    root: Path, target: dict, release: dict, login: dict
) -> dict:
    """Prepare a fresh cycle after explicit publication, retaining run history."""
    from idp_agents.progress import ParticipantActionRequired

    verified = verify_deployed_agent(root, target, release, login)
    url = f"https://{target['domain']}/"
    with httpx.Client(
        auth=httpx.BasicAuth(login["username"], login["password"]),
        timeout=15,
        follow_redirects=False,
        trust_env=False,
    ) as client:

        def request(method, route, **options):
            with client.stream(method, url + route, **options) as response:
                data = bytearray()
                for chunk in response.iter_bytes():
                    if len(data) + len(chunk) > 5 * 1024 * 1024:
                        raise ValueError("Workflow response exceeds its bounded size")
                    data.extend(chunk)
                if (
                    response.status_code == 409
                    and json.loads(data).get("action_required") is True
                ):
                    raise ParticipantActionRequired(
                        "Release activated, but the invoice workflow is busy or "
                        "has changed. Wait for any running agent to finish. "
                        "Refresh the application and choose Restart invoice "
                        "workflow if an earlier run is present.",
                        application_url=url,
                        application_login=login,
                    )
                response.raise_for_status()
            workflow = json.loads(data)
            if (
                not isinstance(workflow, dict)
                or workflow.get("release_sha256") != release["sha256"]
                or workflow.get("capability") != verified["capability"]
                or workflow.get("parent_release_sha256")
                != verified["parent_release_sha256"]
                or workflow.get("document_sha256")
                != verified["artifacts_verified"]["app/samples/invoice-ocr.pdf"]
                or not isinstance(workflow.get("cycle_id"), str)
                or not re.fullmatch("[a-f0-9]{32}", workflow["cycle_id"])
                or not all(
                    key in workflow
                    for key in ("planning", "extraction", "active", "run")
                )
                or (
                    workflow["run"] is not None
                    and not isinstance(workflow["run"], dict)
                )
            ):
                raise ValueError("Workflow differs from the verified application")
            return workflow

        before = request("GET", "api/workflow")
        if before["run"] is not None and before["run"].get("status") == "running":
            raise ParticipantActionRequired(
                "Release activated. An agent is running. Wait for it to finish, "
                "then choose Restart invoice workflow in the application "
                "before starting this exercise.",
                application_url=url,
                application_login=login,
            )
        restarted = before["active"] is not None
        if restarted:
            request(
                "POST",
                "api/run",
                headers={"Origin": url.rstrip("/")},
                json={"action": "restart", "cycle_id": before["cycle_id"]},
            )
        after = request("GET", "api/workflow")
        if (
            any(
                after[key] is not None
                for key in ("planning", "extraction", "active", "run")
            )
            or after.get("available_actions") != ["planning"]
            or (restarted and after["cycle_id"] == before["cycle_id"])
            or (not restarted and after["cycle_id"] != before["cycle_id"])
        ):
            raise ParticipantActionRequired(
                "Release activated, but a fresh invoice cycle was not confirmed. "
                "Refresh the application and check its progress. Wait for any "
                "running agent to finish before restarting the workflow.",
                application_url=url,
                application_login=login,
            )
        return {"cycle_id": after["cycle_id"], "restarted": restarted}


def show_publish_control(root: Path, target: dict, release: dict) -> None:
    """Require a publication click and leave browser access to release verification."""
    import ipywidgets as widgets
    from ipylab import JupyterFrontEnd
    from IPython import get_ipython
    from IPython.display import display
    from idp_agents.progress import (
        ParticipantActionRequired,
        cell_feedback_report,
    )

    button = widgets.Button(description="Publish to EC2", button_style="primary")
    status = widgets.HTML()
    retry_failed = False
    publishing_task = None
    notebook_feedback = getattr(get_ipython(), "_idp_feedback", None)
    origin = notebook_feedback.current_id if notebook_feedback else None

    def feedback(message: str, *, state="waiting", next_action=None) -> None:
        next_action = (
            next_action
            or {
                "action": "Click Publish to EC2.",
                "running": "Please wait.",
                "waiting": "Wait for confirmation.",
                "success": "Continue to section 2.2 for verification and application access.",
                "failed": "Check the command in Systems Manager Run Command before retrying.",
            }[state]
        )
        if notebook_feedback:
            notebook_feedback.update(state, message, next_action, cell_id=origin)
        else:
            status.value = cell_feedback_report(
                "Publish the release to EC2", state, message, next_action
            ).data

    feedback("Release ready.", state="action")

    async def publish():
        nonlocal retry_failed
        activated = False
        frontend = None
        session_id = None
        try:
            # Create a fresh bridge for this click, including after a page reload.
            frontend = JupyterFrontEnd()
            await asyncio.wait_for(frontend.ready(), timeout=2)
            session_id = frontend.sessions.current_session.get("id")
        except Exception:
            # Navigation is optional and must not block EC2 publication.
            frontend = None
            session_id = None
        try:
            record = await asyncio.to_thread(
                publish_release, root, target, release, retry_failed=retry_failed
            )
            command_id = record["command_id"]
            if notebook_feedback:
                notebook_feedback.observe(
                    "Publication command", command_id, cell_id=origin
                )
            started = time.monotonic()
            while time.monotonic() - started < 300:
                receipt = await asyncio.to_thread(
                    verify_publication, root, target, release
                )
                if receipt["status"] == "Success":
                    url = receipt["cloudfront_url"]
                    if url != f"https://{target['domain']}/" or not re.fullmatch(
                        r"https://[a-z0-9]+\.cloudfront\.net/", url
                    ):
                        raise ValueError(
                            "Publication returned an invalid application URL."
                        )
                    activated = True
                    retry_failed = False
                    button.description = "Publish to EC2"
                    try:
                        login = await asyncio.to_thread(load_browser_login, target)
                    except Exception as exc:
                        feedback(
                            "Release activated. Application login could not be retrieved "
                            f"({type(exc).__name__}). The invoice cycle has not been checked.",
                            state="action",
                            next_action="Run section 2.2 to retrieve "
                            "your login. Restart an earlier invoice workflow "
                            "in the application before planning.",
                        )
                        return
                    feedback("Release activated. Preparing the invoice cycle.")
                    try:
                        prepared = await asyncio.to_thread(
                            prepare_deployed_workflow, root, target, release, login
                        )
                    except ParticipantActionRequired as exc:
                        feedback(
                            str(exc),
                            state="action",
                            next_action="Use section 2.2 for application access. "
                            "Complete the application action before planning.",
                        )
                        return
                    except Exception as exc:
                        feedback(
                            f"Release activated. Invoice preparation failed "
                            f"({type(exc).__name__}).",
                            state="failed",
                            next_action="Rerun this cell to prepare the invoice again. "
                            "Publication has already succeeded.",
                        )
                        return
                    advanced = False
                    try:
                        if (
                            session_id
                            and frontend.sessions.current_session.get("id")
                            == session_id
                            and notebook_feedback
                            and notebook_feedback.current_id == origin
                        ):
                            frontend.commands.execute("notebook:select-last-run-cell")
                            frontend.commands.execute("notebook:move-cursor-down")
                            advanced = True
                    except Exception:
                        # A frontend failure cannot change the verified receipt.
                        advanced = False
                    feedback(
                        (
                            "Release activated. Earlier invoice workflow restarted. "
                            "Ready to plan."
                            if prepared["restarted"]
                            else "Release activated. Ready to plan."
                        ),
                        state="success",
                        next_action=(
                            None
                            if advanced
                            else "Select the following instructions and run the "
                            "verification cell yourself."
                        ),
                    )
                    return
                if receipt["status"] not in ("Pending", "InProgress", "Delayed"):
                    retry_failed = receipt["status"] in (
                        "Failed",
                        "Cancelled",
                        "TimedOut",
                    )
                    if retry_failed:
                        button.description = "Retry failed publication"
                    feedback(
                        f"Deployment reported {receipt['status']}.",
                        state="failed",
                    )
                    return
                feedback(f"Deployment status: {receipt['status']}.")
                await asyncio.sleep(2)
            feedback(
                "Checking paused. Deployment may still be running.",
                state="action",
                next_action="Rerun this cell and click Publish to EC2 to reconnect.",
            )
        except Exception as exc:
            reason = type(exc).__name__
            if isinstance(exc, ClientError):
                reason += ": " + exc.response.get("Error", {}).get("Code", "AWS error")
            elif type(exc) in (ValueError, RuntimeError):
                reason += ": " + str(exc)
            if notebook_feedback:
                notebook_feedback.observe("Publication error", reason, cell_id=origin)
            feedback(
                f"Publication failed ({type(exc).__name__}).",
                state="failed",
            )
        finally:
            button.disabled = activated

    def clicked(_):
        nonlocal publishing_task
        if button.disabled:
            return
        button.disabled = True
        feedback("Submitting or reconnecting to the release.", state="running")
        publishing_task = asyncio.create_task(publish())

    button.on_click(clicked)
    display(button, status)
