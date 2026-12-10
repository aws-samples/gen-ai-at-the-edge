# Security design notes

The projects are examples that run in an account dedicated to them. This page lists the choices they make and links to the AWS guidance for production designs. Each project documents its own controls in detail.

## Private model endpoints

The GPU instances run in private subnets and have no public IP address. The inference server either listens on the loopback interface or has a security group that admits its port only from the security groups of the applications that call it.

The model endpoints use HTTP inside the VPC or on the loopback interface, so that the projects focus on the model and the agents. For production, encrypt data in transit as described in [SEC09-BP02 Enforce encryption in transit](https://docs.aws.amazon.com/wellarchitected/latest/security-pillar/sec_protect_data_transit_encrypt.html).

## Browser access

- **SLM chatbots and RAG.** The applications listen on private IP addresses. The user opens them from a Windows client instance in the same subnet, reached through Fleet Manager Remote Desktop.
- **Workshops.** The user reaches the application through Amazon CloudFront over HTTPS. The origin security group admits only the CloudFront origin-facing managed prefix list. See [Restrict access to Application Load Balancers](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/restrict-access-to-load-balancer.html) and [CloudFront managed prefix list](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/LocationsOfEdgeServers.html).

## Administration

The SLM sample and the IDP agents workshop administer their Linux instances through [AWS Systems Manager Session Manager](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager.html), without inbound administration ports. The Windows client instance of the SLM sample is reached through Fleet Manager Remote Desktop.

## Secrets

The SLM sample keeps its database credentials, and the IDP agents workshop its API key and sign-in credentials, in [AWS Secrets Manager](https://docs.aws.amazon.com/secretsmanager/latest/userguide/intro.html), where the applications read them at run time. Do not place credentials in code, configuration files or notebook output.

## Data

The workshops use fictional or public data, and the SLM sample processes only the PDF files that you upload. Do not use real customer data, production credentials or confidential documents with these examples.
