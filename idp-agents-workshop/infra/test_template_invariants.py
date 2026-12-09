"""Template-wide security and placement rules of AGENTS.md section 8, checked on idp-agents-base.yaml."""

from pathlib import Path

import pytest
import yaml

TEMPLATE = Path(__file__).with_name("idp-agents-base.yaml")
TAG = {"Key": "workshop", "Value": "idp-agents-workshop"}
OWN_LOG_ACTIONS = {"logs:CreateLogStream", "logs:PutLogEvents"}
# Types in this template that accept a Tags property.
TAGGABLE = {
    "AWS::CloudFront::Distribution",
    "AWS::EC2::EIP",
    "AWS::EC2::Instance",
    "AWS::EC2::InternetGateway",
    "AWS::EC2::NatGateway",
    "AWS::EC2::RouteTable",
    "AWS::EC2::SecurityGroup",
    "AWS::EC2::Subnet",
    "AWS::EC2::VPC",
    "AWS::EC2::VPCBlockPublicAccessExclusion",
    "AWS::EC2::VPCEndpoint",
    "AWS::IAM::Role",
    "AWS::Lambda::Function",
    "AWS::Logs::LogGroup",
    "AWS::S3::Bucket",
    "AWS::SageMaker::Domain",
    "AWS::SageMaker::Space",
    "AWS::SageMaker::StudioLifecycleConfig",
    "AWS::SageMaker::UserProfile",
    "AWS::SecretsManager::Secret",
    "AWS::SSM::Document",
    "AWS::SSM::Parameter",
}


class _Loader(yaml.SafeLoader):
    pass


def _intrinsic(loader, suffix, node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    if suffix == "GetAtt" and isinstance(value, str):
        value = value.split(".", 1)
    return {"Ref" if suffix == "Ref" else f"Fn::{suffix}": value}


_Loader.add_multi_constructor("!", _intrinsic)
DATA = _Loader(TEMPLATE.read_text()).get_single_data()
RESOURCES = DATA["Resources"]


def of_type(*types):
    return {k: v for k, v in RESOURCES.items() if v["Type"] in types}


def statements(role):
    for policy in role["Properties"].get("Policies", []):
        policy = policy.get("Fn::If", [None, policy])[1]  # conditional inline policy
        for statement in policy.get("PolicyDocument", {}).get("Statement", []):
            actions = statement["Action"]
            yield policy["PolicyName"], set(
                actions if isinstance(actions, list) else [actions]
            ), statement["Resource"]


def test_every_taggable_resource_carries_the_workshop_tag():
    missing = []
    for name, resource in RESOURCES.items():
        if resource["Type"] not in TAGGABLE:
            continue
        tags = resource["Properties"].get("Tags", [])
        if isinstance(tags, dict):  # AWS::SSM::Parameter uses a map
            tags = [{"Key": k, "Value": v} for k, v in tags.items()]
        if TAG not in tags:
            missing.append(name)
    assert not missing
    for name, instance in of_type("AWS::EC2::Instance").items():
        assert instance["Properties"].get("PropagateTagsToVolumeOnCreation"), name


def test_every_log_group_has_a_retention_period():
    for name, group in of_type("AWS::Logs::LogGroup").items():
        assert group["Properties"].get("RetentionInDays"), name
        assert group.get("DeletionPolicy") == "Delete", name


def test_each_function_writes_only_its_own_log_group():
    functions = of_type("AWS::Lambda::Function")
    assert len(functions) == 7
    for name, function in functions.items():
        log_group = function["Properties"]["LoggingConfig"]["LogGroup"]["Ref"]
        role = RESOURCES[function["Properties"]["Role"]["Fn::GetAtt"][0]]
        own = [
            (actions, resource)
            for _, actions, resource in statements(role)
            if actions & OWN_LOG_ACTIONS
        ]
        assert own == [(OWN_LOG_ACTIONS, {"Fn::GetAtt": [log_group, "Arn"]})], name


def test_function_log_management_is_limited_to_the_studio_log_group():
    for name, role in of_type("AWS::IAM::Role").items():
        for policy, actions, resource in statements(role):
            managing = {a for a in actions if a.startswith("logs:")} - OWN_LOG_ACTIONS
            if not managing:
                continue
            assert (name, policy) == ("StudioLogGroupRole", "ManageStudioLogGroup")
            if managing != {"logs:DescribeLogGroups"}:  # describe has no resource ARN
                assert all(
                    "log-group:/aws/sagemaker/studio" in r["Fn::Sub"] for r in resource
                )


def test_only_the_session_manager_policy_is_aws_managed():
    for name, role in of_type("AWS::IAM::Role").items():
        for arn in role["Properties"].get("ManagedPolicyArns", []):
            arn = arn["Fn::Sub"] if isinstance(arn, dict) else arn
            assert arn.endswith(":iam::aws:policy/AmazonSSMManagedInstanceCore"), name


@pytest.mark.parametrize("kind", ["SecurityGroupIngress", "SecurityGroupEgress"])
def test_no_security_group_rule_is_open_to_the_internet(kind):
    rules = [
        rule
        for group in of_type("AWS::EC2::SecurityGroup").values()
        for rule in group["Properties"].get(kind, [])
    ]
    rules += [r["Properties"] for r in of_type(f"AWS::EC2::{kind}").values()]
    if kind == "SecurityGroupIngress":
        assert rules
        assert not [r for r in rules if r.get("CidrIp") or r.get("CidrIpv6")]
    else:
        assert not [r for r in rules if r.get("CidrIpv6") == "::/0"]


def test_bucket_blocks_public_access_and_is_encrypted():
    buckets = of_type("AWS::S3::Bucket")
    assert buckets
    for name, bucket in buckets.items():
        block = bucket["Properties"]["PublicAccessBlockConfiguration"]
        assert set(block.values()) == {True} and len(block) == 4, name
        assert bucket["Properties"]["BucketEncryption"], name


def test_instances_require_imdsv2_and_encrypted_volumes():
    instances = of_type("AWS::EC2::Instance")
    assert len(instances) == 2
    for name, instance in instances.items():
        properties = instance["Properties"]
        assert properties["MetadataOptions"]["HttpTokens"] == "required", name
        volumes = properties["BlockDeviceMappings"]
        assert volumes and all(v["Ebs"]["Encrypted"] for v in volumes), name


def test_gpu_runs_g7e_in_the_los_angeles_local_zone_lax_1b():
    zone = DATA["Parameters"]["LocalZoneAvailabilityZoneId"]
    assert zone["AllowedValues"] == ["usw2-lax1-az2"] == [zone["Default"]]
    gpu = RESOURCES["GpuInstance"]["Properties"]
    assert gpu["InstanceType"] == "g7e.4xlarge"
    subnet = RESOURCES[gpu["SubnetId"]["Ref"]]["Properties"]
    assert subnet["AvailabilityZoneId"] == {"Ref": "LocalZoneAvailabilityZoneId"}
