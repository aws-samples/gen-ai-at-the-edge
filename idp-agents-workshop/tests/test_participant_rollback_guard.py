"""Rollback guard handling of a Delete that follows a cancelled Create."""

import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml

TEMPLATE = Path(__file__).resolve().parents[1] / "infra/idp-agents-base.yaml"
STACK_ID = "arn:aws:cloudformation:us-west-2:123456789012:stack/workshop/id"
ENVIRONMENT = {
    "STACK_ID": STACK_ID,
    "VPC_ID": "vpc-workshop",
    "DOMAIN_NAME": "workshop-studio",
    "AWS_REGION": "us-west-2",
}


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_multi_constructor(
    "!",
    lambda loader, suffix, node: (
        loader.construct_scalar(node)
        if isinstance(node, yaml.ScalarNode)
        else (
            loader.construct_sequence(node)
            if isinstance(node, yaml.SequenceNode)
            else loader.construct_mapping(node)
        )
    ),
)


class RollbackGuardCancelledCreateTest(unittest.TestCase):
    def setUp(self):
        # _Loader subclasses SafeLoader and only maps CloudFormation tags.
        loader = _Loader(TEMPLATE.read_text())
        try:
            template = loader.get_single_data()
        finally:
            loader.dispose()
        resources = template["Resources"]
        code = resources["StudioRollbackGuardFunction"]["Properties"]["Code"]
        self.clients = {
            name: mock.Mock() for name in ("cloudformation", "sagemaker", "efs")
        }
        boto3 = types.SimpleNamespace(client=lambda name, **kw: self.clients[name])
        self.namespace = {}
        with mock.patch.dict(sys.modules, {"boto3": boto3}):
            # Executes the repository's own embedded Lambda source with mocked AWS.
            source = compile(code["ZipFile"], "rollback_guard", "exec")
            exec(source, self.namespace)  # nosec B102

    def respond(self, request_type, physical_id):
        event = {
            "RequestType": request_type,
            "StackId": STACK_ID,
            "RequestId": "request",
            "LogicalResourceId": "StudioRollbackGuard",
            "PhysicalResourceId": physical_id,
            "ResourceProperties": {
                "VpcId": "vpc-workshop",
                "DomainName": "workshop-studio",
            },
            "OldResourceProperties": {
                "VpcId": "vpc-workshop",
                "DomainName": "workshop-studio",
            },
            "ResponseURL": "https://example.s3.us-west-2.amazonaws.com/response",
        }
        with (
            mock.patch.dict(os.environ, ENVIRONMENT),
            mock.patch("urllib.request.urlopen") as urlopen,
        ):
            self.namespace["handler"](event, mock.Mock())
        return json.loads(urlopen.call_args.args[0].data)

    def test_delete_after_cancelled_create_succeeds_without_cleanup(self):
        generated = "workshop-StudioRollbackGuard-S2QXHQ8HS462"
        response = self.respond("Delete", generated)
        self.assertEqual(response["Status"], "SUCCESS")
        self.assertEqual(response["PhysicalResourceId"], generated)
        self.clients["sagemaker"].delete_domain.assert_not_called()
        self.clients["sagemaker"].describe_domain.assert_not_called()

    def test_update_with_generated_identity_is_still_rejected(self):
        response = self.respond("Update", "workshop-StudioRollbackGuard-S2QXHQ8HS462")
        self.assertEqual(response["Status"], "FAILED")
        self.assertIn("Unexpected rollback guard identity", response["Reason"])


if __name__ == "__main__":
    unittest.main()
