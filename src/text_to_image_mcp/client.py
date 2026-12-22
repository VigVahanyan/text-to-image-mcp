"""Image provider client (OpenAI Images API), source loading, saving and the daily quota."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import mimetypes
import re
import socket
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver.exceptions import ToolError

from .config import Settings

SIZES = ("1024x1024", "1536x1024", "1024x1536", "auto")
QUALITIES = ("low", "medium", "high", "auto")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_REDIRECTS = 5

STYLES = {
    "none": "",
    "photoreal": "Photorealistic photograph, natural lighting, 35mm lens, shallow depth of field, high detail.",
    "product": "Clean studio product photo, soft shadows, neutral seamless background, commercial look.",
    "interior": "Architectural interior photograph, wide angle, natural daylight, realistic materials.",
    "cartoon": "Colorful 2D children's cartoon illustration, soft rounded shapes, friendly characters.",
    "watercolor": "Watercolor painting, soft washes, visible paper texture.",
}


class ImageError(ToolError):
    """A user-facing error (bad argument, quota, provider failure)."""


@dataclass
class Rendered:
    data: bytes  # JPEG bytes
    path: Path
    prompt: str
    model: str


def validate(size: str, quality: str, style: str = "none") -> None:
    if size not in SIZES:
        raise ImageError(f"size must be one of {', '.join(SIZES)}")
    if quality not in QUALITIES:
        raise ImageError(f"quality must be one of {', '.join(QUALITIES)}")
    if style not in STYLES:
        raise ImageError(f"style must be one of {', '.join(STYLES)}")


def build_prompt(prompt: str, style: str) -> str:
    prompt = prompt.strip()
    if not prompt:
        raise ImageError("prompt is empty")
    suffix = STYLES[style]
    return f"{prompt}\n\nStyle: {suffix}" if suffix else prompt


def slug(text: str, n: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return s[:n].rstrip("-") or "image"


def is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return is_public_ip(str(ip.ipv4_mapped))
        # Only ordinary global unicast; excludes NAT64 and 6to4, which can embed private IPv4 addresses.
        if ip not in ipaddress.ip_network("2000::/3") or ip.sixtofour:
            return False
    return ip.is_global and not ip.is_multicast


async def resolve_public(host: str, port: int) -> str:
    """Resolve a host to one IP address, refusing hosts with any non-public address."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise ImageError(f"Could not resolve host: {host}") from e
    addresses = [info[4][0] for info in infos]
    if not addresses or not all(is_public_ip(a) for a in addresses):
        raise ImageError("Source URL must point to a public internet address")
    return addresses[0]


class Quota:
    """Daily image counter persisted in output_dir/.usage.json (survives restarts)."""

    def __init__(self, directory: Path, limit: int):
        self.file = directory / ".usage.json"
        self.limit = limit

    def take(self) -> None:
        if self.limit <= 0:
            return
        today = date.today().isoformat()
        try:
            usage = json.loads(self.file.read_text())
        except (OSError, ValueError):
            usage = {}
        if usage.get("day") != today:
            usage = {"day": today, "count": 0}
        if usage["count"] >= self.limit:
            raise ImageError(
                f"Daily image limit reached ({self.limit}). Raise T2I_DAILY_LIMIT or try tomorrow."
            )
        usage["count"] += 1
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(usage))


class ImageClient:
    def __init__(self, settings: Settings, restricted: bool = False):
        if not settings.api_key:
            raise ImageError("OPENAI_API_KEY is not set (add it to the server's env in your MCP config).")
        from openai import AsyncOpenAI

        self.s = settings
        # HTTP mode: callers are remote, so limit sources to our own renders and public URLs.
        self.restricted = restricted
        self.openai = AsyncOpenAI(api_key=settings.api_key, timeout=settings.timeout)
        self.quota = Quota(settings.output_dir, settings.daily_limit)

    async def render(self, prompt: str, size: str, quality: str) -> Rendered:
        self.quota.take()
        try:
            r = await self.openai.images.generate(
                model=self.s.model, prompt=prompt, size=size, quality=quality, n=1,
                output_format="jpeg", output_compression=self.s.jpeg_quality,
            )
        except Exception as e:  # surface provider errors (content policy, billing) to the model
            raise ImageError(f"Image provider error: {e}") from e
        return self._save(base64.b64decode(r.data[0].b64_json), prompt)

    async def edit(self, source: str, prompt: str, size: str, quality: str) -> Rendered:
        name, data, mime = await self.load_source(source)
        self.quota.take()
        try:
            r = await self.openai.images.edit(
                model=self.s.model, image=(name, data, mime), prompt=prompt, size=size,
                quality=quality, output_format="jpeg", output_compression=self.s.jpeg_quality,
            )
        except Exception as e:
            raise ImageError(f"Image provider error: {e}") from e
        return self._save(base64.b64decode(r.data[0].b64_json), prompt)

    async def load_source(self, source: str) -> tuple[str, bytes, str]:
        """Load a source image from an http(s) URL or a local file path."""
        if source.startswith(("http://", "https://")):
            data, mime = await self._download(source)
            name = "source" + (mimetypes.guess_extension(mime) or ".png")
        else:
            path = Path(source).expanduser()
            if self.restricted:
                path = path.resolve()
                if not path.is_relative_to(self.s.output_dir.resolve()):
                    raise ImageError("In HTTP mode, local sources must be images saved by this server")
            if path.suffix.lower() not in IMAGE_EXTS:
                raise ImageError(f"Source must be one of {', '.join(sorted(IMAGE_EXTS))}")
            if not path.is_file():
                raise ImageError(f"File not found: {path}")
            self._check_size(path.stat().st_size)
            data = path.read_bytes()
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            name = path.name
        if mime not in {"image/png", "image/jpeg", "image/webp"}:
            raise ImageError(f"Unsupported image type: {mime}")
        return name, data, mime

    def _check_size(self, size: int) -> None:
        if size > self.s.max_source_bytes:
            raise ImageError(f"Source image is larger than {self.s.max_source_bytes // (1024 * 1024)} MB")

    async def _download(self, source: str) -> tuple[bytes, str]:
        """Fetch a URL, checking every redirect hop and stopping as soon as the size limit is passed."""
        try:
            url = httpx.URL(source)
            # Environment proxies would bypass the pinned address, so ignore them in restricted mode.
            async with httpx.AsyncClient(timeout=30, trust_env=not self.restricted) as http:
                for _ in range(MAX_REDIRECTS + 1):
                    async with http.stream("GET", **await self._target(url)) as resp:
                        if resp.is_redirect:
                            url = url.join(resp.headers["location"])
                            continue
                        if resp.status_code != 200:
                            raise ImageError(f"Could not download image: HTTP {resp.status_code}")
                        data = bytearray()
                        async for chunk in resp.aiter_bytes():
                            self._check_size(len(data) + len(chunk))
                            data += chunk
                        return bytes(data), resp.headers.get("content-type", "image/png").split(";")[0]
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise ImageError(f"Could not download image: {type(e).__name__}") from e
        raise ImageError("Could not download image: too many redirects")

    async def _target(self, url: httpx.URL) -> dict[str, Any]:
        """Request arguments for a URL. In restricted mode, connect to the exact IP that was checked."""
        if url.scheme not in ("http", "https") or not url.host:
            raise ImageError("Source URL must be http(s)")
        headers = {"Accept-Encoding": "identity"}
        if not self.restricted:
            return {"url": url, "headers": headers}
        host = url.raw_host.decode("ascii")
        ip = await resolve_public(host, url.port or (443 if url.scheme == "https" else 80))
        return {
            "url": url.copy_with(host=ip),
            "headers": {**headers, "Host": url.netloc.decode("ascii")},
            "extensions": {"sni_hostname": host},  # keeps TLS verification against the real host name
        }

    def _save(self, data: bytes, prompt: str) -> Rendered:
        self.s.output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(prompt)}"
        path, n = self.s.output_dir / f"{stem}.jpg", 1
        while True:
            try:
                with path.open("xb") as f:  # "x" fails if the file exists, so nothing is overwritten
                    f.write(data)
                break
            except FileExistsError:
                n += 1
                path = self.s.output_dir / f"{stem}-{n}.jpg"
        return Rendered(data=data, path=path, prompt=prompt, model=self.s.model)
