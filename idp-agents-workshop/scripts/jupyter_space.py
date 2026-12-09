"""Minimal Jupyter client for the SageMaker space: REST calls and kernel execution.

Usage:
  jx.py rest METHOD PATH [BODY_JSON_FILE]
  jx.py exec KERNEL_ID CODE_FILE [TIMEOUT]
Reads JX_BASE (…/jupyterlab/default) and JX_JAR (curl cookie jar).
Prints JSON only; never prints cookies.
"""

import json
import os
import struct
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import websocket

BASE = os.environ["JX_BASE"].rstrip("/")


def cookies():
    pairs = {}
    for line in open(os.environ["JX_JAR"]):
        if line.startswith("#HttpOnly_"):
            line = line[len("#HttpOnly_") :]
        elif line.startswith("#") or not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 7:
            pairs[parts[5]] = parts[6]
    return pairs


def headers():
    jar = cookies()
    h = {"Cookie": "; ".join(f"{k}={v}" for k, v in jar.items())}
    if "_xsrf" in jar:
        h["X-XSRFToken"] = jar["_xsrf"]
    return h


def decode(raw):
    if isinstance(raw, bytes):
        count = struct.unpack("!I", raw[:4])[0]
        offsets = struct.unpack("!" + "I" * count, raw[4 : 4 * (count + 1)])
        end = offsets[1] if count > 1 else len(raw)
        raw = raw[offsets[0] : end].decode()
    return json.loads(raw)


def rest(method, path, body_file=None):
    body = json.load(open(body_file)) if body_file else None
    r = httpx.request(method, BASE + path, json=body, headers=headers(), timeout=60)
    return {"http_status": r.status_code, "content": r.json() if r.content else None}


def execute(kernel_id, code_file, timeout=600):
    code = open(code_file).read()
    msg_id, session = uuid4().hex, uuid4().hex
    url = BASE.replace("https://", "wss://", 1)
    url += f"/api/kernels/{kernel_id}/channels?session_id={session}"
    origin = urlsplit(BASE)
    ws = websocket.create_connection(
        url,
        header=[f"Cookie: {headers()['Cookie']}"],
        origin=f"{origin.scheme}://{origin.netloc}",
        timeout=15,
    )
    ws.send(
        json.dumps(
            {
                "header": {
                    "msg_id": msg_id,
                    "username": "e2e",
                    "session": session,
                    "date": datetime.now(timezone.utc).isoformat(),
                    "msg_type": "execute_request",
                    "version": "5.3",
                },
                "parent_header": {},
                "metadata": {},
                "channel": "shell",
                "content": {
                    "code": code,
                    "silent": False,
                    "store_history": False,
                    "user_expressions": {},
                    "allow_stdin": False,
                    "stop_on_error": True,
                },
            }
        )
    )
    out, reply, idle, start = [], None, False, time.monotonic()
    try:
        while time.monotonic() - start < timeout:
            ws.settimeout(5)
            try:
                m = decode(ws.recv())
            except websocket.WebSocketTimeoutException:
                continue
            if m.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind, content = m["header"]["msg_type"], m["content"]
            if kind == "stream":
                out.append(content["text"])
            elif kind == "error":
                out.append(f"{content['ename']}: {content['evalue']}")
            elif kind == "execute_result":
                out.append(content["data"].get("text/plain", ""))
            elif kind == "execute_reply":
                reply = content["status"]
            elif kind == "status" and content["execution_state"] == "idle":
                idle = True
            if reply and idle:
                return {"status": reply, "output": "".join(out)}
        return {"status": "timeout", "output": "".join(out)}
    finally:
        ws.close()


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "rest":
        result = rest(*sys.argv[2:5])
    else:
        result = execute(
            sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 600
        )
    print(json.dumps(result))
