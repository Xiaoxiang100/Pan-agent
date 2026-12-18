"""Operator-side, read-only access to the alphaXiv public paper tools."""

from datetime import date
from email.parser import BytesHeaderParser
import json
from pathlib import Path
import re
import runpy
import subprocess
import time

from public_research import (
    CACHE_TTL, MAX_SNIPPET_BYTES, PublicLookupError, bounded, https_proxy, number,
    text_page, tool,
)

ENDPOINT = "https://api.alphaxiv.org/mcp/v1"
LAUNCHER = Path(__file__).resolve().parents[2] / "A_pan" / "start_research_round.py"
ARXIV_ID = re.compile(r"[0-9]{2}(?:0[1-9]|1[0-2])\.[0-9]{4,5}(?:v[1-9][0-9]{0,3})?\Z")
DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
PRIORITIES = ("default", "historical", "recency", "popular")
DISCOVER = "pan_alphaxiv_discover"
READ = "pan_alphaxiv_read"

TOOLS = (
    tool(DISCOVER, "用 alphaXiv 查找与英文研究问题相关的公开论文，返回题名、论文标识和摘要。",
         {"question": {"type": "string", "minLength": 1, "maxLength": 600},
          "keywords": {"type": "array", "minItems": 1, "maxItems": 12,
                       "items": {"type": "string", "minLength": 1, "maxLength": 80}},
          "difficulty": {"type": "number", "minimum": 1, "maximum": 10},
          "published_after": {"type": "string", "format": "date"},
          "published_before": {"type": "string", "format": "date"},
          "prioritize": {"type": "string", "enum": list(PRIORITIES)}},
         ["question", "keywords", "difficulty"]),
    tool(READ, "通过 alphaXiv 分页读取公开 arXiv 论文的正文，使用数字编号并可附版本。",
         {"arxiv_id": {"type": "string", "pattern": ARXIV_ID.pattern.removesuffix(r"\Z") + "$",
                       "description": "例如 2402.12192 或 2402.12192v2"},
          "start_line": {"type": "integer", "minimum": 1, "maximum": 100000, "default": 1},
          "max_lines": {"type": "integer", "minimum": 1, "maximum": 180, "default": 120}},
         ["arxiv_id"]),
)


def plain_text(value, field, limit):
    if not isinstance(value, str) or not 1 <= len(value) <= limit:
        raise ValueError(f"{field} must contain 1 to {limit} characters")
    if "://" in value or any(ord(character) < 32 for character in value) or not value.strip():
        raise ValueError(f"{field} must contain plain research text")
    return value.strip()


def publication_date(value):
    if not isinstance(value, str) or not DATE.fullmatch(value):
        raise ValueError("Publication dates must use YYYY-MM-DD")
    return date.fromisoformat(value)


def response_parts(raw):
    headers, separator, body = raw.partition(b"\r\n\r\n")
    if not separator:
        raise PublicLookupError("alphaXiv returned an invalid HTTP response")
    status_line, _, fields = headers.partition(b"\r\n")
    status_match = re.fullmatch(rb"HTTP/[0-9.]+ ([0-9]{3})(?: [^\r\n]*)?", status_line)
    if not status_match:
        raise PublicLookupError("alphaXiv returned an invalid HTTP status")
    return int(status_match.group(1)), BytesHeaderParser().parsebytes(fields), body


def rpc_result(body, content_type, request_id):
    try:
        if content_type == "application/json":
            messages = [json.loads(body)]
        elif content_type == "text/event-stream":
            messages = []
            for event in body.replace(b"\r\n", b"\n").split(b"\n\n"):
                data = b"\n".join(line[5:].lstrip(b" ") for line in event.split(b"\n")
                                  if line.startswith(b"data:"))
                if data:
                    messages.append(json.loads(data))
        else:
            raise ValueError
        for message in messages:
            if isinstance(message, dict) and message.get("id") == request_id:
                if isinstance(message.get("result"), dict):
                    return message["result"]
                raise PublicLookupError("alphaXiv rejected the requested MCP operation")
    except (UnicodeError, ValueError):
        pass
    raise PublicLookupError("alphaXiv returned an invalid MCP response")


class AlphaXiv:
    def __init__(self):
        self.cached_paper = None
        self.handlers = {DISCOVER: self.discover, READ: self.read}

    def discover(self, question, keywords, difficulty, published_after=None,
                 published_before=None, prioritize=None):
        if not isinstance(keywords, list) or not 1 <= len(keywords) <= 12:
            raise ValueError("keywords must be an array of 1 to 12 strings")
        if type(difficulty) not in {int, float} or not 1 <= difficulty <= 10:
            raise ValueError("difficulty must be a number from 1 to 10")
        arguments = {"question": plain_text(question, "question", 600),
                     "keywords": [plain_text(keyword, "keyword", 80) for keyword in keywords],
                     "difficulty": difficulty}
        if published_after is not None:
            arguments["published_after"] = publication_date(published_after).isoformat()
        if published_before is not None:
            arguments["published_before"] = publication_date(published_before).isoformat()
        if arguments.get("published_after", "") > arguments.get("published_before", "9999-12-31"):
            raise ValueError("published_after must be on or before published_before")
        if prioritize is not None:
            if prioritize not in PRIORITIES:
                raise ValueError("Invalid paper ranking priority")
            arguments["prioritize"] = prioritize
        result = self.call("discover_papers", arguments)
        excerpt = bounded(result, MAX_SNIPPET_BYTES)
        return {"provider": "alphaXiv", "text": excerpt, "truncated": excerpt != result}

    def read(self, arxiv_id, start_line=1, max_lines=120):
        if not isinstance(arxiv_id, str) or not ARXIV_ID.fullmatch(arxiv_id):
            raise ValueError("arxiv_id must be a public numeric arXiv identifier")
        start_line = number(start_line, "start_line", 1, 100000)
        max_lines = number(max_lines, "max_lines", 1, 180)
        url = f"https://arxiv.org/abs/{arxiv_id}"
        if (self.cached_paper and self.cached_paper[0] == arxiv_id
                and time.monotonic() - self.cached_paper[1] < CACHE_TTL):
            result = self.cached_paper[2]
        else:
            result = self.call("get_paper_content", {"url": url, "fullText": True})
            self.cached_paper = (arxiv_id, time.monotonic(), result)
        return {"provider": "alphaXiv", "arxiv_id": arxiv_id, "url": url,
                **text_page(result, start_line, max_lines)}

    @staticmethod
    def call(name, arguments):
        try:
            # Reuse the IsoWave reader and its owner/mode and literal parsing checks.
            token = runpy.run_path(str(LAUNCHER))["alpha_token"]()
        except (OSError, RuntimeError, UnicodeError):
            raise PublicLookupError("alphaXiv operator credential is unavailable") from None
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        initialized, reply_headers = request(
            headers, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                    "clientInfo": {"name": "pan-room", "version": "1.0"}}, 1, 12,
        )
        protocol = initialized.get("protocolVersion")
        session = reply_headers.get("Mcp-Session-Id")
        if not isinstance(protocol, str) or not DATE.fullmatch(protocol):
            raise PublicLookupError("alphaXiv returned an invalid MCP protocol version")
        headers["MCP-Protocol-Version"] = protocol
        if session is not None:
            if not re.fullmatch(r"[!-~]{1,256}", session):
                raise PublicLookupError("alphaXiv returned an invalid MCP session identifier")
            headers["Mcp-Session-Id"] = session
        request(headers, "notifications/initialized", {}, None, 12)
        result, _ = request(headers, "tools/call", {"name": name, "arguments": arguments}, 2, 90)
        if result.get("isError"):
            raise PublicLookupError("alphaXiv could not complete the paper lookup")
        content = result.get("content")
        if not isinstance(content, list):
            raise PublicLookupError("alphaXiv returned no readable paper text")
        texts = [item["text"] for item in content if isinstance(item, dict)
                 and item.get("type") == "text" and isinstance(item.get("text"), str)]
        if not texts:
            raise PublicLookupError("alphaXiv returned no readable paper text")
        text = "\n\n".join(texts)
        return text.replace(token, "[redacted]")


def request(headers, method, params, request_id, timeout):
    payload = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id is not None:
        payload["id"] = request_id
    body = json.dumps(payload, ensure_ascii=False)
    # Disable curl's config files. The token reaches only curl's stdin and the
    # fixed TLS endpoint, not a command argument, redirect, or room process.
    config = [f"header = {json.dumps(key + ': ' + value)}" for key, value in headers.items()]
    config.append("data-binary = " + json.dumps(body, ensure_ascii=False))
    command = ["/usr/bin/curl", "--disable", "--silent", "--include", "--suppress-connect-headers",
               "--config", "-", "--proto", "=https", "--max-time", str(timeout),
               "--connect-timeout", "8", "--max-filesize", str(1024 * 1024),
               "--proxy", https_proxy(), "--noproxy", "", ENDPOINT]
    try:
        response = subprocess.run(command, input=("\n".join(config) + "\n").encode(),
                                  capture_output=True, timeout=timeout + 2)
    except (OSError, subprocess.TimeoutExpired):
        raise PublicLookupError("alphaXiv transport is unavailable. Retry shortly.") from None
    if response.returncode == 63:
        raise PublicLookupError("alphaXiv response exceeds the 1 MiB limit")
    if response.returncode:
        raise PublicLookupError("alphaXiv transport is unavailable. Retry shortly.")
    status, reply_headers, body = response_parts(response.stdout)
    if status == 401:
        raise PublicLookupError("alphaXiv rejected the operator credential (HTTP 401)")
    if status == 403:
        raise PublicLookupError("alphaXiv refused access (HTTP 403)")
    if status == 429:
        raise PublicLookupError("alphaXiv is rate limited (HTTP 429). Retry later.")
    if request_id is None and status in {200, 202}:
        return {}, reply_headers
    if status != 200:
        raise PublicLookupError(f"alphaXiv request failed (HTTP {status}). Retry shortly.")
    return rpc_result(body, reply_headers.get_content_type(), request_id), reply_headers
