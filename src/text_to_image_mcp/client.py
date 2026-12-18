"""Image provider client (OpenAI Images API), source loading, saving and the daily quota."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
from mcp.server.mcpserver.exceptions import ToolError

from .config import Settings

SIZES = ("1024x1024", "1536x1024", "1024x1536", "auto")
QUALITIES = ("low", "medium", "high", "auto")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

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
    def __init__(self, settings: Settings):
        if not settings.api_key:
            raise ImageError("OPENAI_API_KEY is not set (add it to the server's env in your MCP config).")
        from openai import AsyncOpenAI

        self.s = settings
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
            async with httpx.AsyncClient(timeout=30, follow_redirects=True) as http:
                resp = await http.get(source)
            if resp.status_code != 200:
                raise ImageError(f"Could not download image: HTTP {resp.status_code}")
            data = resp.content
            mime = resp.headers.get("content-type", "image/png").split(";")[0]
            name = "source" + (mimetypes.guess_extension(mime) or ".png")
        else:
            path = Path(source).expanduser()
            if path.suffix.lower() not in IMAGE_EXTS:
                raise ImageError(f"Source must be one of {', '.join(sorted(IMAGE_EXTS))}")
            if not path.is_file():
                raise ImageError(f"File not found: {path}")
            data = path.read_bytes()
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            name = path.name
        if mime not in {"image/png", "image/jpeg", "image/webp"}:
            raise ImageError(f"Unsupported image type: {mime}")
        if len(data) > self.s.max_source_bytes:
            raise ImageError("Source image is larger than 20 MB")
        return name, data, mime

    def _save(self, data: bytes, prompt: str) -> Rendered:
        self.s.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.s.output_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(prompt)}.jpg"
        path.write_bytes(data)
        return Rendered(data=data, path=path, prompt=prompt, model=self.s.model)
