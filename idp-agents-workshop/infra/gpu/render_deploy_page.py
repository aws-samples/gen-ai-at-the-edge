"""Write the GPU files into the Deploy the model page, or check that the page matches them.

Usage: render_deploy_page.py PAGE [--check]

Each file appears on the page between <!-- begin:NAME --> and <!-- end:NAME --> as a shell
block that writes the file, so the page always carries the tested sources.
"""

import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK_SHA256 = "221132cf7d6d81a247c62804be04f77cbe7f3e876f74dfc46c978c0c28a3f4be"
BLOCKS = {
    "requirements-gpu.lock": (
        "/opt/idp/requirements-gpu.lock",
        f"echo '{LOCK_SHA256}  /opt/idp/requirements-gpu.lock' | sha256sum -c",
    ),
    "model.sha256": (
        "/opt/idp/model.sha256",
        "(cd /opt/idp/models/qwen35-9b && sha256sum -c /opt/idp/model.sha256)",
    ),
    "idp-vllm.service": ("/etc/systemd/system/idp-vllm.service", None),
    "idp-guard.service": ("/etc/systemd/system/idp-guard.service", None),
    "inference_guard.py": ("/opt/idp/guard/inference_guard.py", None),
}


def block(name):
    destination, after = BLOCKS[name]
    content = (HERE / name).read_text()
    if not content.endswith("\n") or re.search(r"^EOF$", content, re.M):
        raise ValueError(f"{name} must end with a newline and contain no EOF line")
    lines = ["```bash"]
    if not destination.startswith("/etc/systemd/"):
        lines.append(f"mkdir -p {Path(destination).parent}")
    lines += [f"cat > {destination} <<'EOF'", content + "EOF"]
    if after:
        lines.append(after)
    lines.append("```")
    return f"<!-- begin:{name} -->\n" + "\n".join(lines) + f"\n<!-- end:{name} -->"


def render(page_text):
    if hashlib.sha256((HERE / "requirements-gpu.lock").read_bytes()).hexdigest() != (
        LOCK_SHA256
    ):
        raise ValueError("requirements-gpu.lock does not match LOCK_SHA256")
    for name in BLOCKS:
        pattern = re.compile(
            rf"<!-- begin:{re.escape(name)} -->.*?<!-- end:{re.escape(name)} -->", re.S
        )
        if len(pattern.findall(page_text)) != 1:
            raise ValueError(f"The page needs exactly one block for {name}")
        page_text = pattern.sub(lambda _: block(name), page_text)
    return page_text


def main(argv):
    page = Path(argv[1])
    current = page.read_text()
    expected = render(current)
    if "--check" in argv[2:]:
        if current != expected:
            print(f"{page} does not match the GPU source files", file=sys.stderr)
            return 1
        print(f"{page} matches the GPU source files")
        return 0
    page.write_text(expected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
