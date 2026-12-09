# Intelligent document processing agents workshop

This folder holds the participant files of the workshop **Build and Deploy Intelligent Document Processing Agents to the AWS Hybrid Edge**. All companies, people and invoices in it are fictional.

## Setup

The workshop stack installs this folder into the JupyterLab space as `~/idp-agents-workshop` and creates the **IDP agents (Python 3.12)** kernel. Follow the workshop instructions to launch the stack and deploy the model. Then open the notebooks in the `labs` folder in this order:

1. `Getting started - Verify the environment.ipynb`
2. `Lab 1 - Build Test and Package the Planning Agent.ipynb`
3. `Lab 2 - Extract Validate and Export Invoice Data.ipynb`
4. `Lab 3 - Deploy and Test Both Agent Releases.ipynb`
5. `Lab 4 - Recover Document Operations with Human Oversight.ipynb`

Run each notebook from top to bottom with the IDP agents kernel. Results are saved in the `outputs` folder. Labs 2 and 3 read the results of the labs before them, and Lab 4 runs on its own.

If a dependency check fails, stop and restart the JupyterLab space so that its lifecycle configuration repairs the environment. The space keeps an existing workshop folder. To install a fresh copy, rename the `idp-agents-workshop` folder before the restart.

## Contents

| Folder | Contents |
| --- | --- |
| `labs` | The notebooks and the supplied invoices |
| `support` | The `idp_agents` modules, the PDF skill, the setup scripts and the JupyterLab dependency lock |
| `localzone` | The invoice application and its dependency lock for the application instance |

`SHA256SUMS` lists the SHA-256 checksum of every other file. The workshop code is licensed under the MIT No Attribution license in `LICENSE`. `THIRD-PARTY-LICENSES` lists the components that the workshop installs and their licenses.
