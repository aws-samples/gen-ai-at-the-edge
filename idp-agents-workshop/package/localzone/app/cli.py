"""Entry point of the provisioned EC2 systemd service and the latency Run Command."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    if sys.argv[1:2] == ["latency"]:
        from idp_agents.latency import main as measure

        return measure(sys.argv[2:])
    if sys.argv[1:] != ["serve"]:
        raise SystemExit("Usage: python -m app.cli serve | latency <requests>")
    from app.deployment_runtime import serve

    serve()


if __name__ == "__main__":
    main()
