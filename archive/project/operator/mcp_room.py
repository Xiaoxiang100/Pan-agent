#!/usr/bin/env python3
"""stdio MCP with a fixed research room shell and shared public research tools."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from alphaxiv_research import AlphaXiv, TOOLS as ALPHAXIV_TOOLS
from public_research import PublicLookupError, PublicResearch

ROOM = sys.argv[1]
if ROOM not in {"gemini", "astra"}:
    sys.exit("Expected gemini or astra")
CTL = str(Path(__file__).with_name("panctl").resolve())
TOOL = {"name": "pan_shell", "description": "在已分配的独立研究工作区执行 Bash。可编辑代码、训练、查询监控。耗时训练请在工作区后台启动。",
        "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}},
                        "required": ["command"], "additionalProperties": False}}
PUBLIC = PublicResearch(ALPHAXIV_TOOLS, AlphaXiv().handlers)
NEW_TRAIN_PATTERN = re.compile(r"(?:^|[\s;&|(])(?:python3?(?:\.\d+)?\s+)?(?:\./)?(?:launch\.py|run\.py\s+train)\b")


def clock_state():
    try:
        completed = subprocess.run([CTL, "status", "--room", ROOM], capture_output=True, check=True,
                                   text=True, timeout=8)
        return json.loads(completed.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise PublicLookupError("Could not verify the paired research clock. Retry shortly.") from None


def proposal_deadline():
    state = clock_state()
    end = state.get("proposal_end", state.get("end"))
    if state.get("proposal_active") and type(end) in {int, float}:
        return end
    if state.get("active") and state.get("phase") == "draining":
        raise PublicLookupError("The proposal window has ended (draining phase); public lookup tools are closed.")
    raise PublicLookupError("The paired research clock is not active.")


def public_call(name, arguments):
    try:
        deadline = proposal_deadline()
        if time.time() >= deadline:
            raise PublicLookupError("The paired research proposal deadline has passed.")
        response = PUBLIC.dispatch(name, arguments)
        if time.time() >= deadline:
            raise PublicLookupError("The paired research proposal deadline has passed.")
    except PublicLookupError as error:
        return {"content": [{"type": "text", "text": str(error)}], "isError": True}
    return {"content": [{"type": "text", "text": json.dumps(response, ensure_ascii=False)}],
            "isError": False}


def handle(req):
    method = req["method"]
    if method == "initialize":
        return {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                "serverInfo": {"name": "pan-room", "version": "1.1"}}
    if method == "tools/list":
        return {"tools": [TOOL, *PUBLIC.tools]}
    if method == "ping":
        return {}
    if method == "tools/call":
        params = req["params"]
        name = params.get("name")
        if name in PUBLIC.handlers:
            return public_call(name, params.get("arguments", {}))
        if name != "pan_shell":
            raise ValueError("Unknown tool")
        cmd = params["arguments"]["command"]
        if not isinstance(cmd, str) or len(cmd.encode()) > 100000:
            raise ValueError("Expected a shell command of at most 100 KB")
        # Enforce the VERIFY.md rule technically: during draining phase, already-started
        # runs may finish and be evaluated/archived, but launching new training is blocked.
        try:
            state = clock_state()
        except PublicLookupError as error:
            return {"content": [{"type": "text", "text": str(error)}], "isError": True}
        if not state.get("active"):
            return {"content": [{"type": "text", "text": "The research round is not active."}], "isError": True}
        if not state.get("proposal_active") and NEW_TRAIN_PATTERN.search(cmd):
            return {
                "content": [{
                    "type": "text",
                    "text": (
                        "Proposal window has ended (draining phase). Launching new training "
                        "(launch.py / run.py train) is disabled. Wait for any already-started run "
                        "to finish, then finalize FINAL.md, RESEARCH.md, and git tag."
                    ),
                }],
                "isError": True,
            }
        # SSH only transports fixed argv and reads the requested script through stdin.
        with tempfile.TemporaryFile() as out:
            rc = subprocess.run([CTL, "exec", ROOM, "/bin/bash", "-s"], input=cmd.encode(),
                                stdout=out, stderr=subprocess.STDOUT).returncode
            size = out.tell()
            out.seek(max(0, size - 8000))
            message = out.read().decode(errors="replace")
        if size > 8000:
            message = "[最后 8000 字节]\n" + message
        return {"content": [{"type": "text", "text": f"exit={rc}\n{message}"}], "isError": bool(rc)}
    raise NotImplementedError(method)


for line in sys.stdin:
    req = {}
    try:
        req = json.loads(line)
        if "id" not in req:
            continue
        result = {"result": handle(req)}
    except Exception as err:
        result = {"error": {"code": -32601 if isinstance(err, NotImplementedError) else -32602,
                            "message": str(err)}}
    print(json.dumps({"jsonrpc": "2.0", "id": req.get("id"), **result}), flush=True)
