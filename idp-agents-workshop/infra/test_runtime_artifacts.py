"""Unit tests for the workshop archive copy in RuntimeArtifactsFunction, loaded from idp-agents-base.yaml."""

import hashlib
import io
import os
import types

import pytest

from test_studio_log_group import function_source

os.environ.setdefault(
    "AWS_DEFAULT_REGION", "us-west-2"
)  # The module creates its S3 client at import.
module = types.ModuleType("runtime_artifacts")
exec(
    compile(function_source("RuntimeArtifactsFunction"), "runtime_artifacts", "exec"),
    module.__dict__,
)  # nosec B102

URL = (
    "https://ws-assets-prod-iad-r-pdx-f3b3f9f1a7d6a3d0.s3.us-west-2.amazonaws.com/"
    "b55c21a7-1481-49a7-82ae-6520b0cecbea/idp-agents-workshop-v1.tar.gz"
)
BODY = b"archive bytes"
STACK = "arn:aws:cloudformation:us-west-2:111122223333:stack/idp-agents/abc"


@pytest.fixture
def calls(monkeypatch):
    seen = {"urls": [], "puts": []}

    def urlopen(url, timeout):
        seen["urls"].append(url)
        return io.BytesIO(seen.get("body", BODY))

    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(
        module,
        "s3",
        types.SimpleNamespace(put_object=lambda **kw: seen["puts"].append(kw)),
    )
    return seen


def event(url=URL, digest=hashlib.sha256(BODY).hexdigest()):
    props = {
        "BucketName": "bucket",
        "WorkshopContentUrl": url,
        "WorkshopContentSha256": digest,
    }
    return {"ResourceProperties": props, "StackId": STACK}


def test_copies_the_verified_archive(calls):
    module._mirror(event())
    (put,) = calls["puts"]
    assert put["Key"] == f"workshop/{hashlib.sha256(BODY).hexdigest()}.tar.gz"
    assert put["Body"] == BODY and put["ExpectedBucketOwner"] == "111122223333"


@pytest.mark.parametrize(
    "url",
    [
        URL.replace("https://", "http://"),
        URL.replace("b55c21a7", "a55c21a7"),
        "https://example.com/b55c21a7-1481-49a7-82ae-6520b0cecbea/x.tar.gz",
        URL + "?x=1",
    ],
)
def test_other_urls_are_refused_before_download(calls, url):
    with pytest.raises(ValueError, match="Invalid workshop archive"):
        module._mirror(event(url=url))
    assert calls["urls"] == []


def test_checksum_mismatch_is_refused(calls):
    with pytest.raises(ValueError, match="checksum mismatch"):
        module._mirror(event(digest="0" * 64))
    assert calls["puts"] == []


def test_oversized_archive_is_refused(calls):
    calls["body"] = b"x" * (module.WORKSHOP_LIMIT + 1)
    with pytest.raises(ValueError, match="size or checksum"):
        module._mirror(event(digest=hashlib.sha256(calls["body"]).hexdigest()))
    assert calls["puts"] == []
