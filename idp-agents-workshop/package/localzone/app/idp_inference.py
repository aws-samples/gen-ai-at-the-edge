"""Load the inference connection of this workshop and verify the model endpoint.

The guard on the GPU instance serves HTTP inside the VPC. The connection accepts only
an http:// address with a private IPv4 host and the /v1 path, sends no proxy traffic and
follows no redirects. The API key stays in a file with mode 0600.
"""

import ipaddress
import json
import os
import re
import socket
import stat
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    OpenerDirector,
    ProxyHandler,
    Request,
    build_opener,
)

REGION = "us-west-2"
MAX_RESPONSE_BYTES = 64 * 1024
REQUEST_TIMEOUT = 240
PARAMETER_PATTERN = r"/idp-agents/[A-Za-z0-9_.-]+/inference"
# B105: a format rule and a variable name below, not credentials.
TOKEN_PATTERN = r"[A-Za-z0-9_-]{32,128}"  # nosec B105
VERSION_PATTERN = r"[A-Za-z0-9-]{32,64}"  # Secrets Manager version ID
# These values name configuration variables and contain no credentials.
ENVIRONMENT_FIELDS = {
    "base_url": "IDP_INFERENCE_URL",
    "model_id": "IDP_INFERENCE_MODEL",
    "token_file": "IDP_INFERENCE_TOKEN_FILE",  # nosec B105
}


@dataclass(frozen=True)
class InferenceConnection:
    """Nonsecret connection settings. The API key stays in its protected file."""

    base_url: str
    model_id: str
    token_file: Path

    def read_token(self) -> str:
        """Read the API key after validating its file and contents."""
        return _token(self)


def _token(connection: InferenceConnection) -> str:
    try:
        descriptor = os.open(connection.token_file, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            mode = os.fstat(stream.fileno()).st_mode
            if not stat.S_ISREG(mode):
                raise ValueError("The API key must be stored in a regular file.")
            if stat.S_IMODE(mode) not in (0o600, 0o400):
                raise ValueError("The API key file must have mode 0600 or 0400.")
            raw = stream.read(257)
            if len(raw) > 256:
                raise ValueError("The API key file exceeds the supported size.")
            value = raw.decode("ascii").strip()
    except (OSError, UnicodeError):
        raise ValueError("Cannot read the API key file.") from None
    if not re.fullmatch(TOKEN_PATTERN, value):
        raise ValueError("The API key file must contain one API key.")
    return value


def load_connection(
    config_file: Path | None = None, *, parameter_name: str | None = None
) -> InferenceConnection:
    """Load the connection from the environment, a file or the stack's SSM parameter."""
    if any(name in os.environ for name in ENVIRONMENT_FIELDS.values()):
        values = {
            key: os.environ.get(name, "") for key, name in ENVIRONMENT_FIELDS.items()
        }
    elif config_file is None and (
        parameter_name is not None or "IDP_INFERENCE_PARAMETER" in os.environ
    ):
        values = _parameter_settings(
            parameter_name
            if parameter_name is not None
            else os.environ["IDP_INFERENCE_PARAMETER"]
        )
    else:
        if parameter_name is not None:
            raise ValueError(
                "Choose a configuration file or Parameter Store, not both."
            )
        path = config_file or Path.home() / "idp-state/inference.json"
        try:
            with path.open("rb") as stream:
                raw = stream.read(16 * 1024 + 1)
            if len(raw) > 16 * 1024:
                raise ValueError
            values = json.loads(raw)
        except (OSError, ValueError):
            raise ValueError(
                "The inference settings are missing or invalid. Restart the "
                "JupyterLab space so that its lifecycle configuration sets "
                "IDP_INFERENCE_PARAMETER."
            ) from None
    connection = _connection(values)
    _token(connection)
    return connection


def _private_http_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        host = ipaddress.ip_address(parts.hostname or "")
        return (
            parts.scheme == "http"
            and host.version == 4
            and host.is_private
            and not host.is_loopback
            and not any(character.isspace() or ord(character) < 32 for character in url)
            and parts.username is None
            and parts.password is None
            and "?" not in url
            and "#" not in url
            and (parts.port is None or 1 <= parts.port <= 65535)
            and parts.path == "/v1"
        )
    except ValueError:
        return False


def _connection(values: dict) -> InferenceConnection:
    """Validate the nonsecret settings before opening the API key."""
    if not isinstance(values, dict) or any(
        not isinstance(values.get(key), str) or not values[key].strip()
        for key in ENVIRONMENT_FIELDS
    ):
        raise ValueError("The address, the model ID and the API key file are required.")
    url = values["base_url"].strip().rstrip("/")
    if not _private_http_url(url):
        raise ValueError(
            "Use the inference address of this stack: http://<private IPv4>:8080/v1."
        )
    model = values["model_id"].strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}", model):
        raise ValueError("The model ID is invalid.")
    token_file = Path(values["token_file"]).expanduser()
    if not token_file.is_absolute():
        raise ValueError("The API key file path must be absolute.")
    return InferenceConnection(url, model, token_file)


def _read_parameter(session, options, parameter_name: str) -> dict:
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        with closing(session.client("ssm", config=options)) as client:
            response = client.get_parameter(Name=parameter_name, WithDecryption=False)
    except (BotoCoreError, ClientError):
        raise ConnectionError(
            "Cannot read the inference parameter in US West (Oregon). Check the "
            "execution role, the parameter name and AWS connectivity."
        ) from None
    try:
        parameter = response["Parameter"]
        raw = parameter["Value"]
        if not isinstance(raw, str) or len(raw.encode("utf-8")) > 16 * 1024:
            raise ValueError
        settings = json.loads(raw)
        if (
            not isinstance(settings, dict)
            or set(settings)
            != {"schema_version", "base_url", "model_id", "credential_secret_arn"}
            or type(settings["schema_version"]) is not int
            or settings["schema_version"] != 1
            or parameter["Name"] != parameter_name
            or parameter["Type"] != "String"
        ):
            raise ValueError
        identity = re.fullmatch(
            rf"arn:aws:ssm:{REGION}:([0-9]{{12}}):parameter"
            + re.escape(parameter_name),
            parameter["ARN"],
        )
        secret_arn = settings["credential_secret_arn"]
        if (
            identity is None
            or not isinstance(secret_arn, str)
            or not re.fullmatch(
                rf"arn:aws:secretsmanager:{REGION}:"
                + identity[1]
                + r":secret:[A-Za-z0-9/_+=.@-]{1,512}-[A-Za-z0-9]{6}",
                secret_arn,
            )
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError, RecursionError):
        raise ValueError(
            "The inference parameter has an invalid schema or scope."
        ) from None
    return settings


def _read_api_key(session, options, secret_arn: str) -> tuple[str, str]:
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        with closing(session.client("secretsmanager", config=options)) as client:
            response = client.get_secret_value(
                SecretId=secret_arn, VersionStage="AWSCURRENT"
            )
    except (BotoCoreError, ClientError):
        raise ConnectionError(
            "Cannot read the API key secret. Check the execution role."
        ) from None
    try:
        raw = response["SecretString"]
        version = response["VersionId"]
        if (
            response["ARN"] != secret_arn
            or not isinstance(raw, str)
            or len(raw.encode("utf-8")) > 4096
            or not isinstance(version, str)
            or not re.fullmatch(VERSION_PATTERN, version)
        ):
            raise ValueError
        token = json.loads(raw)["api_key"]
        if not isinstance(token, str) or not re.fullmatch(TOKEN_PATTERN, token):
            raise ValueError
    except (KeyError, TypeError, ValueError, RecursionError):
        raise ValueError("The API key secret must contain one valid api_key.") from None
    return token, version


def _store_token(root: Path, version: str, token: str) -> Path:
    """Write the API key once per secret version into a 0700 directory, as mode 0600."""
    if not isinstance(version, str) or not re.fullmatch(VERSION_PATTERN, version):
        raise ValueError("The API key secret has an invalid version ID.")
    credentials = root / ".state/inference"
    if root.is_symlink() or not root.is_dir():
        raise ValueError(
            "The workshop root must exist and must not be a symbolic link."
        )
    for directory in (root / ".state", credentials):
        if directory.is_symlink():
            raise ValueError("API key directories must not use symbolic links.")
        directory.mkdir(mode=0o700, exist_ok=True)
        directory.chmod(0o700)
    destination = credentials / version
    if destination.is_symlink():
        raise ValueError("API key directories must not use symbolic links.")
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=credentials) as directory:
            staging = Path(directory)
            descriptor = os.open(
                staging / "inference.token", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(token)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.rename(staging, destination)
            except OSError:
                if not destination.is_dir() or destination.is_symlink():
                    raise
    path = destination / "inference.token"
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        mode = os.fstat(stream.fileno()).st_mode
        if (
            not stat.S_ISREG(mode)
            or stat.S_IMODE(mode) not in (0o400, 0o600)
            or stream.read(4097) != token.encode("utf-8")
        ):
            raise ValueError("The stored API key does not match the current secret.")
    return path


def _parameter_settings(parameter_name: str) -> dict:
    """Read the stack's inference parameter and store the current API key version."""
    import boto3
    from botocore.config import Config

    if not isinstance(parameter_name, str) or not re.fullmatch(
        PARAMETER_PATTERN, parameter_name
    ):
        raise ValueError("Use the /idp-agents/DEPLOYMENT/inference parameter name.")
    session = boto3.Session(region_name=REGION)
    options = Config(
        connect_timeout=5, read_timeout=10, retries={"total_max_attempts": 1}
    )
    settings = _read_parameter(session, options, parameter_name)
    root = Path(__file__).absolute().parents[2]  # workspace root, outside localzone/
    values = {
        "base_url": settings["base_url"],
        "model_id": settings["model_id"],
        "token_file": str(root / ".state/inference/inference.token"),
    }
    _connection(values)
    secret_arn = settings["credential_secret_arn"]
    token, version = _read_api_key(session, options, secret_arn)
    values["token_file"] = str(_store_token(root, version, token))
    return values


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def _request(
    opener: OpenerDirector,
    connection: InferenceConnection,
    token: str,
    route: str,
    body: dict | None = None,
) -> object:
    data = json.dumps(body).encode() if body is not None else None
    request = Request(  # the address is validated as http:// with a private IPv4 host
        connection.base_url + route,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with opener.open(request, timeout=REQUEST_TIMEOUT) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError(
                "The inference response exceeded the connection-check limit."
            )
        return json.loads(raw)
    except HTTPError as error:
        messages = {
            400: "The inference guard rejected the request. Check the model settings.",
            401: "The guard rejected the API key. Configure the guard again with the "
            "API key secret of this stack.",
            404: "The inference route was not found. Check the inference address.",
            429: "Inference capacity is busy. Wait briefly, then rerun this cell.",
            503: "The model is not ready. Check the idp-vllm and idp-guard services "
            "on the GPU instance.",
            504: "Inference exceeded its deadline. Check the GPU instance.",
        }
        error.close()
        raise ConnectionError(
            messages.get(
                error.code,
                f"Inference returned HTTP {error.code}. No redirect or retry was attempted.",
            )
        ) from None
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            message = "The inference request timed out. Check the security groups and the guard."
        elif isinstance(error.reason, ConnectionRefusedError):
            message = (
                "The GPU instance refused the connection. Start the idp-guard service."
            )
        elif isinstance(error.reason, socket.gaierror):
            message = "The inference address could not be resolved."
        else:
            message = "Cannot reach the inference guard. Check the routes and security groups."
        raise ConnectionError(message) from None
    except (TimeoutError, OSError):
        raise ConnectionError(
            "The inference connection failed or timed out. Check the network path."
        ) from None
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("Inference returned invalid JSON.") from None


def verify_connection(connection: InferenceConnection) -> dict[str, object]:
    """Check model discovery and one text generation. Never retry or follow redirects."""
    token = _token(connection)
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    started = time.monotonic()
    inventory = _request(opener, connection, token, "/models")
    if not isinstance(inventory, dict) or not isinstance(inventory.get("data"), list):
        raise ValueError("Inference returned an invalid model listing.")
    if connection.model_id not in [
        item.get("id") for item in inventory["data"] if isinstance(item, dict)
    ]:
        raise ValueError("The configured model is not available at this endpoint.")
    completion = _request(
        opener,
        connection,
        token,
        "/chat/completions",
        {
            "model": connection.model_id,
            "messages": [
                {"role": "user", "content": "Reply with the single word READY."}
            ],
            "max_tokens": 32,
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    try:
        choice = completion["choices"][0]
        text = choice["message"]["content"]
        if (
            completion["model"] != connection.model_id
            or choice["finish_reason"] != "stop"
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError
    except (KeyError, IndexError, TypeError, ValueError):
        raise ValueError(
            "Inference did not return a complete text response from the model."
        ) from None
    usage = completion.get("usage")
    token_usage = None
    if usage is not None:
        if not isinstance(usage, dict):
            raise ValueError("Inference returned invalid token-usage metrics.")
        token_usage = {
            key: usage.get(key)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        if any(
            value is not None and (type(value) is not int or value < 0)
            for value in token_usage.values()
        ) or (
            all(value is not None for value in token_usage.values())
            and token_usage["total_tokens"]
            != token_usage["prompt_tokens"] + token_usage["completion_tokens"]
        ):
            raise ValueError("Inference returned invalid token-usage metrics.")
    return {
        "model_id": connection.model_id,
        "response": text.strip().replace(token, "[redacted]")[:200],
        "http_requests": 2,
        "model_calls": 1,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "token_usage": token_usage,
    }
