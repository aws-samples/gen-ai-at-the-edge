"""Delegate the connection settings and checks to the bundled inference helper."""

from importlib import import_module
from pathlib import Path
import sys


def _module():
    app = str(Path(__file__).resolve().parents[2] / "localzone/app")
    if app not in sys.path:
        sys.path.insert(0, app)
    try:
        return import_module("idp_inference")
    except ImportError as exc:
        raise RuntimeError(
            "The workshop's localzone/app/idp_inference.py is unavailable. Restart the "
            "JupyterLab space so that it installs the complete workshop folder."
        ) from exc


def load_connection(config_file=None):
    loader = _module().load_connection
    return loader() if config_file is None else loader(config_file)


def verify_connection(connection):
    return _module().verify_connection(connection)
