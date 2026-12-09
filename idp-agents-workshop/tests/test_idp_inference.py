"""Unit tests for the inference connection: address rules, key file and AWS settings."""

import json
import os

import pytest

from app import idp_inference as inference

KEY = "A" * 48
ARN = "arn:aws:secretsmanager:us-west-2:111122223333:secret:idp-agents-inference-api-key-AbCdEf"
PARAMETER = "/idp-agents/idp-agents/inference"


@pytest.mark.parametrize(
    "url, valid",
    [
        ("http://10.90.4.25:8080/v1", True),
        ("http://172.16.0.9/v1", True),
        ("https://10.90.4.25:8080/v1", False),
        ("http://8.8.8.8:8080/v1", False),
        ("http://127.0.0.1:8080/v1", False),
        ("http://inference.example.com:8080/v1", False),
        ("http://10.90.4.25:8080/v2", False),
        ("http://user:pw@10.90.4.25:8080/v1", False),
        ("http://10.90.4.25:8080/v1?x=1", False),
    ],
)
def test_address_rules(url, valid):
    assert inference._private_http_url(url) is valid


def write_key(path, mode=0o600, value=KEY):
    path.write_text(value)
    path.chmod(mode)
    return path


def test_load_from_environment(tmp_path, monkeypatch):
    token = write_key(tmp_path / "inference.token")
    monkeypatch.setenv("IDP_INFERENCE_URL", "http://10.90.4.25:8080/v1/")
    monkeypatch.setenv("IDP_INFERENCE_MODEL", "Qwen/Qwen3.5-9B")
    monkeypatch.setenv("IDP_INFERENCE_TOKEN_FILE", str(token))
    connection = inference.load_connection()
    assert connection.base_url == "http://10.90.4.25:8080/v1"
    assert connection.read_token() == KEY
    assert KEY not in repr(connection)


@pytest.mark.parametrize(
    "mode, value", [(0o644, KEY), (0o600, "short"), (0o600, KEY + "!")]
)
def test_key_file_rules(tmp_path, mode, value):
    token = write_key(tmp_path / "inference.token", mode, value)
    connection = inference.InferenceConnection(
        "http://10.90.4.25:8080/v1", "Qwen/Qwen3.5-9B", token
    )
    with pytest.raises(ValueError):
        connection.read_token()


class FakeClient:
    def __init__(self, responses):
        self.responses = responses

    def get_parameter(self, **kwargs):
        return self.responses["ssm"]

    def get_secret_value(self, **kwargs):
        return self.responses["secretsmanager"]

    def close(self):
        pass


class FakeSession:
    def __init__(self, responses):
        self.responses = responses

    def client(self, name, config=None):
        return FakeClient(self.responses)


def parameter(value=None, name=PARAMETER):
    value = value or {
        "schema_version": 1,
        "base_url": "http://10.90.4.25:8080/v1",
        "model_id": "Qwen/Qwen3.5-9B",
        "credential_secret_arn": ARN,
    }
    return {
        "Parameter": {
            "Name": name,
            "Type": "String",
            "Value": json.dumps(value),
            "ARN": "arn:aws:ssm:us-west-2:111122223333:parameter" + name,
        }
    }


def secret(raw=None, arn=ARN):
    return {
        "ARN": arn,
        "SecretString": raw if raw is not None else json.dumps({"api_key": KEY}),
        "VersionId": "a" * 36,
    }


def test_parameter_scope():
    settings = inference._read_parameter(
        FakeSession({"ssm": parameter()}), None, PARAMETER
    )
    assert settings["credential_secret_arn"] == ARN
    other_account = dict(parameter())
    other_account["Parameter"] = dict(
        other_account["Parameter"],
        Value=json.dumps(
            {
                "schema_version": 1,
                "base_url": "http://10.90.4.25:8080/v1",
                "model_id": "Qwen/Qwen3.5-9B",
                "credential_secret_arn": ARN.replace("111122223333", "444455556666"),
            }
        ),
    )
    with pytest.raises(ValueError):
        inference._read_parameter(FakeSession({"ssm": other_account}), None, PARAMETER)


@pytest.mark.parametrize(
    "raw", ["not json", json.dumps({"api_key": "short"}), json.dumps({"key": KEY}), KEY]
)
def test_secret_format(raw):
    with pytest.raises(ValueError):
        inference._read_api_key(FakeSession({"secretsmanager": secret(raw)}), None, ARN)


def test_store_token_once_per_version(tmp_path):
    token, version = inference._read_api_key(
        FakeSession({"secretsmanager": secret()}), None, ARN
    )
    first = inference._store_token(tmp_path, version, token)
    second = inference._store_token(tmp_path, version, token)
    assert first == second and first.read_text() == KEY
    assert first.parent.name == version
    assert os.stat(first).st_mode & 0o777 == 0o600
    assert os.stat(first.parent.parent).st_mode & 0o777 == 0o700
    with pytest.raises(ValueError):
        inference._store_token(tmp_path, version, "B" * 48)


@pytest.mark.parametrize(
    "version", ["../" + "a" * 32, "a" * 31, "a/" * 20, "a" * 65, 7]
)
def test_store_token_rejects_unsafe_version_ids(tmp_path, version):
    with pytest.raises(ValueError, match="invalid version ID"):
        inference._store_token(tmp_path, version, KEY)
    assert not (tmp_path / ".state").exists()


def test_parameter_name_rule():
    with pytest.raises(ValueError):
        inference._parameter_settings("/other-workshop/x/inference")
