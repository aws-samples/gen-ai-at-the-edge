"""Read-only AWS Local Zone placement check. No AWS mutations."""

from __future__ import annotations


def verify_local_zone_instance(ec2, instance_id: str) -> dict:
    """Reject instances outside a Local Zone based on the EC2 ZoneType API."""
    reservations = ec2.describe_instances(InstanceIds=[instance_id]).get(
        "Reservations", []
    )
    instances = [i for r in reservations for i in r.get("Instances", [])]
    if len(instances) != 1:
        raise ValueError("Expected exactly one EC2 instance")
    i = instances[0]
    zone = i["Placement"]["AvailabilityZone"]
    details = ec2.describe_availability_zones(ZoneNames=[zone])["AvailabilityZones"]
    if len(details) != 1 or details[0].get("ZoneType") != "local-zone":
        raise ValueError("EC2 instance is not in a verified Local Zone")
    subnet = ec2.describe_subnets(SubnetIds=[i["SubnetId"]])["Subnets"][0]
    if subnet.get("AvailabilityZone") != zone:
        raise ValueError("Subnet and instance Availability Zones differ")
    return {
        "instance_id": instance_id,
        "zone": zone,
        "zone_type": details[0]["ZoneType"],
        "subnet_id": subnet["SubnetId"],
        "state": i["State"]["Name"],
    }
