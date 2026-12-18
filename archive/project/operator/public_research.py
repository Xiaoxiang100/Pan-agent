"""Read-only public literature and source lookup for both research rooms."""

import base64
import binascii
from collections import OrderedDict, deque
import html
import json
from pathlib import PurePosixPath
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
import urllib.request

PROVIDERS = {
    "OpenAlex": "https://api.openalex.org",
    "Crossref": "https://api.crossref.org",
    "GitHub": "https://api.github.com",
}
TEXT_SUFFIXES = frozenset("""
    .py .pyi .c .h .cpp .hpp .cu .cuh .cc .cxx .m .jl .rs .go
    .js .ts .jsx .tsx .java .scala .lua .r .sh .bash .ps1
    .cmake .toml .ini .cfg .yaml .yml .md .rst .adoc .tex
""".split())
TEXT_NAMES = frozenset({
    "readme", "license", "copying", "notice", "authors", "changelog",
    "makefile", "dockerfile", "requirements.txt", "cmakelists.txt",
    "package.json", "tsconfig.json",
})
BLOCKED_DIRS = frozenset("""
    checkpoint checkpoints ckpt weight weights pretrained model_weights
    model_zoo artifact artifacts archive archives output outputs prediction
    predictions release releases download downloads tensorboard
""".split())
REPO_FORMAT = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}\Z")
PATH_PART = re.compile(r"[A-Za-z0-9_+()-][A-Za-z0-9_. +()-]{0,119}\Z")
REF_FORMAT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]{0,99}\Z")
BLOB_SHA = re.compile(r"[0-9a-f]{40}\Z")
MAX_FILE_BYTES = 128 * 1024
MAX_SNIPPET_BYTES = 12_000
PROVIDER_TIMEOUT = 7
CACHE_TTL = 600
RATE_WINDOW = 60
CALLS_PER_MINUTE = 24
GITHUB_CALLS_PER_HOUR = 24

QUERY = {"type": "string", "minLength": 2, "maxLength": 160}
SEARCH_LIMIT = {"type": "integer", "minimum": 1, "maximum": 8, "default": 5}
REPO = {"type": "string", "description": "GitHub owner/repository"}
SOURCE_PATH = {"type": "string", "description": "Path within the repository"}
SOURCE_REF = {"type": "string", "description": "Branch, tag, or commit SHA. Default is the default branch."}


def tool(name, description, properties, required):
    return {"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": properties, "required": required,
        "additionalProperties": False,
    }}


TOOLS = (
    tool("pan_paper_search", "查询公开论文目录，返回标题、摘要、年份和 DOI（如来源提供）。",
         {"query": QUERY, "limit": SEARCH_LIMIT}, ["query"]),
    tool("pan_repo_search", "按名称和说明查询 GitHub 公共仓库，或查询已知的 owner/repo。",
         {"query": QUERY, "limit": SEARCH_LIMIT}, ["query"]),
    tool("pan_repo_list", "查看 GitHub 公共仓库中可读取的文本源码、文档和目录。",
         {"repo": REPO, "path": SOURCE_PATH, "ref": SOURCE_REF,
          "offset": {"type": "integer", "minimum": 0, "maximum": 1000, "default": 0}}, ["repo"]),
    tool("pan_repo_read", "按行读取 GitHub 公共仓库中的源码或文档。返回 Git 对象 SHA。",
         {"repo": REPO, "path": SOURCE_PATH, "ref": SOURCE_REF,
          "start_line": {"type": "integer", "minimum": 1, "maximum": 100000, "default": 1},
          "max_lines": {"type": "integer", "minimum": 1, "maximum": 180, "default": 120}},
         ["repo", "path"]),
)


class PublicLookupError(RuntimeError):
    """A bounded lookup failed without exposing operator or provider internals."""


class RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def https_proxy():
    proxy = urllib.request.getproxies().get("https")
    if proxy:
        parts = urlsplit(proxy)
        if parts.scheme in {"http", "https"} and parts.hostname and not (
            parts.username or parts.password or parts.path not in {"", "/"}
            or parts.query or parts.fragment
        ):
            return proxy
    return ""


def make_opener():
    # Our operator network needs its HTTPS forward proxy. Refuse credentials and
    # never install urllib's HTTP auth, cookie, or netrc integrations.
    proxy = https_proxy()
    trusted_proxy = {"https": proxy} if proxy else {}
    return urllib.request.build_opener(urllib.request.ProxyHandler(trusted_proxy), RejectRedirects())


def bounded(value, limit):
    if not isinstance(value, str):
        return ""
    return value.encode("utf-8", errors="replace")[:limit].decode("utf-8", errors="ignore")


def compact(value, limit):
    return bounded(" ".join(bounded(value, 24_000).split()), limit)


def query_text(value):
    if not isinstance(value, str):
        raise ValueError("query must be a string")
    if any(ord(c) < 32 for c in value) or "://" in value or len(value) > 160:
        raise ValueError("query must be plain academic or repository search text")
    value = " ".join(value.split())
    if len(value) < 2:
        raise ValueError("query must contain at least 2 characters")
    return value


def number(value, field, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{field} must be an integer from {lo} to {hi}")
    return value


def repo_name(value):
    if not isinstance(value, str) or not REPO_FORMAT.fullmatch(value):
        raise ValueError("repo must be a GitHub owner/repository")
    parts = value.split("/")
    if parts[1] in {".", ".."}:
        raise ValueError("Invalid repository name")
    return "/".join(parts)


def repo_path(value, *, allow_empty=False):
    if value == "" and allow_empty:
        return ""
    if not isinstance(value, str) or len(value) > 240:
        raise ValueError("path must be a relative repository path of at most 240 characters")
    segments = value.split("/")
    if not all(PATH_PART.fullmatch(part) and part == part.strip() for part in segments):
        raise ValueError("path must use normal visible repository components")
    if BLOCKED_DIRS.intersection(part.lower() for part in segments):
        raise ValueError("Model weights, artifacts and download directories are unsupported")
    return value


def repo_ref(value):
    if value is None:
        return {}
    if not isinstance(value, str) or not REF_FORMAT.fullmatch(value) or ".." in value or "//" in value:
        raise ValueError("ref must be a branch, tag, or commit SHA")
    return {"ref": value}


def is_text_path(value):
    path = PurePosixPath(value)
    basename = path.name.lower()
    return (path.suffix.lower() in TEXT_SUFFIXES or basename in TEXT_NAMES
            or any(basename.startswith(name + ".") for name in ("license", "copying", "notice"))
               and path.suffix.lower() in {".txt", ".md", ".rst"})


def openalex_abstract(inverted):
    if not isinstance(inverted, dict):
        return ""
    words = {}
    for word, positions in inverted.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            if type(position) is int and 0 <= position < 600:
                words[position] = bounded(word, 128)
    return compact(" ".join(words[position] for position in sorted(words)), 1400)


def openalex_item(item):
    venue = ((item.get("primary_location") or {}).get("source") or {})
    return {"title": compact(item.get("display_name"), 400),
            "year": item.get("publication_year"), "venue": compact(venue.get("display_name"), 160),
            "doi": compact(item.get("doi"), 240).removeprefix("https://doi.org/"),
            "url": compact(item.get("doi") or item.get("id"), 260),
            "authors": [compact((author.get("author") or {}).get("display_name"), 100)
                        for author in (item.get("authorships") or [])[:8]],
            "abstract": openalex_abstract(item.get("abstract_inverted_index"))}


def crossref_item(item):
    title = (item.get("title") or [""])[0]
    author_names = [" ".join(filter(None, (author.get("given"), author.get("family"))))
                    for author in (item.get("author") or [])[:8]]
    date = (item.get("published") or {}).get("date-parts") or [[None]]
    abstract = html.unescape(re.sub(r"<[^>]*>", " ", bounded(item.get("abstract"), 12_000)))
    return {"title": compact(title, 400), "year": date[0][0] if date[0] else None,
            "venue": compact((item.get("container-title") or [""])[0], 160),
            "doi": compact(item.get("DOI"), 240), "url": compact(item.get("URL"), 260),
            "authors": [compact(name, 100) for name in author_names], "abstract": compact(abstract, 1400)}


def github_item(item):
    name = item.get("full_name")
    if item.get("private") is not False or not isinstance(name, str) or not REPO_FORMAT.fullmatch(name):
        return None
    return {"repo": name, "url": "https://github.com/" + name,
            "description": compact(item.get("description"), 480),
            "default_branch": compact(item.get("default_branch"), 100),
            "language": compact(item.get("language"), 100),
            "license": compact((item.get("license") or {}).get("spdx_id"), 80)}


class PublicResearch:
    def __init__(self, extra_tools=(), extra_handlers=None):
        self.opener = make_opener()
        self.cache = OrderedDict()
        self.calls = deque()
        self.github_calls = deque()
        self.handlers = {
            "pan_paper_search": self.paper_search,
            "pan_repo_search": self.repo_search,
            "pan_repo_list": self.repo_list,
            "pan_repo_read": self.repo_read,
            **(extra_handlers or {}),
        }
        self.tools = (*TOOLS, *extra_tools)

    @staticmethod
    def consume(events, limit, window, message):
        stamp = time.monotonic()
        while events and events[0] <= stamp - window:
            events.popleft()
        if len(events) >= limit:
            raise PublicLookupError(message)
        events.append(stamp)

    def dispatch(self, name, arguments):
        spec = next((item["inputSchema"] for item in self.tools if item["name"] == name), None)
        if spec is None:
            raise ValueError("Unknown tool")
        if not isinstance(arguments, dict) or set(arguments) - set(spec["properties"]):
            allowed = ", ".join(sorted(spec["properties"]))
            required = ", ".join(spec["required"])
            raise ValueError(f"Unexpected argument for {name}. Allowed: [{allowed}]; Required: [{required}]")
        missing = sorted(set(spec["required"]) - set(arguments))
        if missing:
            required = ", ".join(spec["required"])
            allowed = ", ".join(sorted(spec["properties"]))
            raise ValueError(f"Missing required argument(s) {missing} for {name}. Required: [{required}]; Allowed: [{allowed}]")
        self.consume(self.calls, CALLS_PER_MINUTE, RATE_WINDOW,
                     "This room reached 24 public lookup calls per minute. Retry shortly.")
        return {"untrusted_public_content": True, **self.handlers[name](**arguments)}

    def get(self, provider, path, parameters=None, *, max_bytes=1_000_000):
        url = PROVIDERS[provider] + path
        if parameters:
            url += "?" + urlencode(parameters)
        cached = self.cache.get(url)
        if cached and time.monotonic() - cached[0] < CACHE_TTL:
            self.cache.move_to_end(url)
            return cached[1]
        headers = {"User-Agent": "PanSharpening-Research/1.0", "Accept": "application/json",
                   "Accept-Encoding": "identity"}
        if provider == "GitHub":
            headers.update({"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
        request = urllib.request.Request(url, headers=headers)
        payload = self.fetch(provider, request, max_bytes)
        self.cache[url] = (time.monotonic(), payload)
        if len(self.cache) > 24:
            self.cache.popitem(last=False)
        return payload

    def fetch(self, provider, request, max_bytes):
        for attempt in range(2):
            if attempt:
                time.sleep(0.25)
            if provider == "GitHub":
                self.consume(self.github_calls, GITHUB_CALLS_PER_HOUR, 3600,
                             "This room reached 24 uncached GitHub API requests per hour.")
            try:
                with self.opener.open(request, timeout=PROVIDER_TIMEOUT) as response:
                    data = response.read(max_bytes + 1)
            except HTTPError as error:
                status = error.code
                error.close()
                if not attempt and 500 <= status < 600:
                    continue
                if status in {403, 429}:
                    raise PublicLookupError(f"{provider} refused the request or is rate limited. Retry later.") from None
                if status == 404:
                    raise PublicLookupError(f"{provider} public item unavailable (404).") from None
                raise PublicLookupError(f"{provider} request failed (HTTP {status}).") from None
            except (URLError, OSError):
                if not attempt:
                    continue
                raise PublicLookupError(f"{provider} connection unavailable. Retry later.") from None
            if len(data) > max_bytes:
                raise PublicLookupError(f"{provider} response exceeds the size limit")
            try:
                return json.loads(data)
            except (UnicodeError, ValueError):
                raise PublicLookupError(f"{provider} returned invalid JSON.") from None

    def paper_search(self, query, limit=5):
        query = query_text(query)
        limit = number(limit, "limit", 1, 8)
        try:
            payload = self.get("OpenAlex", "/works", {"search": query, "per_page": limit,
                               "select": "id,doi,display_name,publication_year,primary_location,authorships,abstract_inverted_index"})
            items = [openalex_item(item) for item in payload["results"][:limit]]
            if items:
                return {"provider": "OpenAlex", "results": items}
        except PublicLookupError:
            pass
        payload = self.get("Crossref", "/works", {"query.bibliographic": query, "rows": limit})
        return {"provider": "Crossref",
                "results": [crossref_item(item) for item in payload["message"]["items"][:limit]]}

    def repo_search(self, query, limit=5):
        query = query_text(query)
        limit = number(limit, "limit", 1, 8)
        if REPO_FORMAT.fullmatch(query):
            item = self.get("GitHub", "/repos/" + quote(repo_name(query), safe="/"))
            public = github_item(item)
            return {"provider": "GitHub", "results": [public] if public else []}
        if ":" in query:
            raise ValueError("Use search terms or owner/repository")
        payload = self.get("GitHub", "/search/repositories",
                           {"q": query + " in:name,description is:public", "per_page": limit})
        return {"provider": "GitHub", "results": [public for item in payload["items"][:limit]
                                                  if (public := github_item(item))]}

    def directory(self, repo, path, ref):
        endpoint = "/repos/" + quote(repo, safe="/") + "/contents"
        if path:
            endpoint += "/" + quote(path, safe="/")
        items = self.get("GitHub", endpoint, ref)
        if not isinstance(items, list):
            raise PublicLookupError("GitHub path is not a supported directory")
        return items

    def repo_list(self, repo, path="", ref=None, offset=0):
        repo, path, params = repo_name(repo), repo_path(path, allow_empty=True), repo_ref(ref)
        offset = number(offset, "offset", 0, 1000)
        visible = []
        raw = self.directory(repo, path, params)
        for item in raw:
            kind, entry = item.get("type"), item.get("path")
            try:
                entry = repo_path(entry)
            except ValueError:
                continue
            if not belongs_to(entry, path):
                continue
            if kind == "dir" or (kind == "file" and is_text_path(entry)):
                visible.append({"path": entry, "type": kind, "size": item.get("size")})
        page = visible[offset:offset + 50]
        next_offset = offset + len(page)
        return {"provider": "GitHub", "repo": repo, "path": path, "ref": ref,
                "entries": page, "next_offset": next_offset if next_offset < len(visible) else None,
                "provider_listing_may_be_capped": len(raw) == 1000}

    def repo_read(self, repo, path, ref=None, start_line=1, max_lines=120):
        repo, path, params = repo_name(repo), repo_path(path), repo_ref(ref)
        start_line = number(start_line, "start_line", 1, 100000)
        max_lines = number(max_lines, "max_lines", 1, 180)
        if not is_text_path(path):
            raise ValueError("Only recognized documentation, configuration and source files are supported")
        parent, _, _ = path.rpartition("/")
        items = self.directory(repo, parent, params)
        entry = next((item for item in items if item.get("path") == path), None)
        if not entry or entry.get("type") != "file":
            raise PublicLookupError("Public regular file unavailable. Symlinks and submodules are unsupported.")
        sha, size = entry.get("sha"), entry.get("size")
        if not isinstance(sha, str) or not BLOB_SHA.fullmatch(sha):
            raise PublicLookupError("GitHub did not provide a valid file identity")
        if type(size) is not int or not 0 <= size <= MAX_FILE_BYTES:
            raise PublicLookupError("File exceeds the 128 KiB source limit")
        # Read the exact blob proven by the listing. Do not follow Contents API
        # redirects, download_url, submodules, or links appearing inside the text.
        blob = self.get("GitHub", f"/repos/{quote(repo, safe='/')}/git/blobs/{sha}",
                        max_bytes=200_000)
        text = decode_blob(blob, sha, size)
        return {"provider": "GitHub", "repo": repo, "path": path, "ref": ref, "blob_sha": sha,
                **text_page(text, start_line, max_lines)}


def text_page(text, start_line, max_lines):
    lines = text.splitlines()
    if start_line > max(1, len(lines)):
        raise ValueError("start_line is past the end of this file")
    excerpt, end = [], start_line - 1
    remaining = MAX_SNIPPET_BYTES
    line_truncated = False
    for line in lines[start_line - 1:start_line - 1 + max_lines]:
        line_size = len(line.encode("utf-8")) + 1
        if line_size > remaining:
            if not excerpt:
                excerpt.append(bounded(line, remaining))
                end += 1
                line_truncated = True
            break
        excerpt.append(line)
        remaining -= line_size
        end += 1
    return {"start_line": start_line, "end_line": end, "total_lines": len(lines),
            "next_start_line": end + 1 if end < len(lines) else None,
            "first_line_byte_truncated": line_truncated, "text": "\n".join(excerpt)}


def belongs_to(entry, directory):
    return entry.rpartition("/")[0] == directory


def decode_blob(blob, sha, size):
    try:
        if blob["encoding"] != "base64" or blob["sha"] != sha or blob["size"] != size:
            raise ValueError
        raw = base64.b64decode("".join(blob["content"].split()), validate=True)
        if len(raw) != size:
            raise ValueError
        text = raw.decode("utf-8-sig")
    except (KeyError, TypeError, UnicodeError, ValueError, binascii.Error):
        raise PublicLookupError("GitHub object is not a supported UTF-8 text file") from None
    if text.startswith("version https://git-lfs.github.com/spec/v1") or any(
        ord(character) < 32 and character not in "\t\r\n" for character in text
    ):
        raise PublicLookupError("Git LFS pointers and files with binary control bytes are unsupported")
    return text
