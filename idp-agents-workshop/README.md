# Build and Deploy Intelligent Document Processing Agents to the AWS Hybrid Edge

This folder holds the source of the AWS Workshop Studio workshop **Build and Deploy Intelligent Document Processing Agents to the AWS Hybrid Edge**. In the workshop, participants build an example of an agentic AI solution for intelligent document processing in their own AWS account. They create [Strands Agents](https://strandsagents.com/) in Amazon SageMaker AI JupyterLab that read fictional supplier invoices with Qwen3.5-9B served by [vLLM](https://docs.vllm.ai/) on a GPU instance in the AWS Local Zone `us-west-2-lax-1b`. They validate the extracted financial data with deterministic rules, evaluate the agents against known answers, deploy them to the Local Zone and recover a document operation through a human approval step.

All companies, people and invoices in this folder are fictional.

This folder is independent of the rest of the repository. It shares no code, template or dependency with the samples at the repository root.

## Layout

| Path | Content |
|---|---|
| `package/` | Participant package that the stack installs in JupyterLab: the Getting started notebook, the four lab notebooks, the `idp_agents` support modules, the PDF skill, invoices, evaluation cases and the invoice application for the Local Zone |
| `infra/` | AWS CloudFormation template `idp-agents-base.yaml`, the GPU service files and inference guard, the hashed dependency locks with their build script, and the template tests |
| `release/` | Release tools: archive build, template security gate and third-party license list |
| `evaluation/` | Generator and ground truth of the evaluation invoices, with their tests |
| `tests/` | Tests of the package, the notebooks and the invoice application |
| `scripts/` | Maintainer tools: notebook formatting check, end-to-end runner and JupyterLab space client for live tests |
| `diagrams/` | Sources of the workshop diagrams with their alternative text |

## Run the workshop

Follow the workshop in AWS Workshop Studio. Its Getting started chapter launches the stack from a quick-create link with the released template and participant archive, which are pinned by SHA-256. The workshop runs in your own AWS account and creates resources that are charged to that account until you delete the stack, as described on its Clean up page.

## Run the tests and checks

The tests need Python 3.12 with the packages pinned in `package/support/studio-requirements.lock`. The lock targets Linux on x86_64. From this folder:

```bash
pytest infra tests evaluation
black --check package infra release evaluation tests scripts
IDP_WORKSHOP=package python scripts/format_lab1_black.py --check
bandit -r package release scripts -x '*/tests/*'
bandit -c evaluation/pyproject.toml -r infra evaluation
cfn-lint infra/idp-agents-base.yaml
python release/scan_template.py
```

`release/scan_template.py` runs the pinned Checkov version, as described at the top of the script. The browser tests of the invoice application run when `IDP_TEST_CHROME` names a headless Chrome, and the template scan test runs when `CHECKOV` names Checkov 3.4.14.

## Build a release

`python release/build_archive.py OUTPUT.tar.gz` writes `package/SHA256SUMS`, builds the participant archive, checks it with the installer embedded in the template and prints its SHA-256. Each release uses new file names for the template, the archive and its `SHA256SUMS` file.

## Dependencies

The template, the participant archive and `SHA256SUMS` pin every dependency by version and SHA-256. Update a dependency in a new workshop release: change `package/pyproject.toml`, regenerate the locks with `infra/locks/build_locks.py`, run the tests and checks, and build a new archive. Automated dependency pull requests that change files in this folder alone break these pins.

## Security

See [CONTRIBUTING](../CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](../LICENSE) file. Third-party components and their licenses are listed in [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES).
