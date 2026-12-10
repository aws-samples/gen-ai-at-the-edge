# Edge services

The projects in this repository run language models on Amazon EC2 GPU instances outside the parent AWS Region, in an AWS Local Zone. This page names the services involved and links to their documentation.

## AWS Local Zones

A Local Zone extends an AWS Region to a metropolitan area. A subnet in a Local Zone belongs to a VPC of the parent Region, so instances in the Local Zone and in the Region communicate over the VPC network. Each Local Zone belongs to a zone group, and the account opts in to the zone group before it creates subnets there. Disabling a zone group later requires a request to AWS Support.

The projects use the Los Angeles Local Zones of US West (Oregon). The instance types offered differ between Local Zones, so each project names the zone and instance type it was tested with.

- [What is AWS Local Zones?](https://docs.aws.amazon.com/local-zones/latest/ug/what-is-aws-local-zones.html)
- [Available Local Zones](https://docs.aws.amazon.com/local-zones/latest/ug/available-local-zones.html)
- [Getting started with AWS Local Zones](https://docs.aws.amazon.com/local-zones/latest/ug/getting-started.html), including the zone group opt-in

## AWS Outposts

AWS Outposts brings AWS infrastructure to a site that the customer operates, as Outposts racks or Outposts servers. An Outpost is connected to its parent Region and extends a VPC to the site.

The projects in this repository are deployed and tested in a Local Zone. The [SLM chatbots and RAG](../slm-chatbots-rag/) sample can store its knowledge base documents in Amazon S3 on Outposts when an Outpost is available.

- [What is AWS Outposts?](https://docs.aws.amazon.com/outposts/latest/userguide/what-is-outposts.html) (racks)
- [What is AWS Outposts servers?](https://docs.aws.amazon.com/outposts/latest/server-userguide/what-is-outposts.html)
- [Amazon S3 on Outposts](https://docs.aws.amazon.com/AmazonS3/latest/s3-outposts/S3onOutposts.html)

## Connecting a company site

Applications at a company site can reach a VPC, and through it the Local Zone subnets, over an AWS Site-to-Site VPN connection or an AWS Direct Connect connection. None of the projects in this repository creates these connections.

- [What is AWS Site-to-Site VPN?](https://docs.aws.amazon.com/vpn/latest/s2svpn/VPC_VPN.html)
- [What is AWS Direct Connect?](https://docs.aws.amazon.com/directconnect/latest/UserGuide/Welcome.html)
