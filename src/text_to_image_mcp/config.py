"""Runtime configuration, overridable through environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    api_key: str | None = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY"))
    model: str = field(default_factory=lambda: os.environ.get("T2I_MODEL", "gpt-image-2.6-sunburst"))
    # Where rendered images are saved on disk.
    output_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("T2I_OUTPUT_DIR", Path.home() / "Pictures" / "text-to-image-mcp")
        ).expanduser()
    )
    # Max images per day (counted in a file in output_dir); 0 = unlimited. Guards API spend.
    daily_limit: int = field(default_factory=lambda: _env_int("T2I_DAILY_LIMIT", 50))
    # JPEG quality (0-100) of the image returned to the model; keeps tool output small.
    jpeg_quality: int = field(default_factory=lambda: _env_int("T2I_JPEG_QUALITY", 85))
    timeout: float = field(default_factory=lambda: float(os.environ.get("T2I_TIMEOUT", "180")))
    max_source_bytes: int = 20 * 1024 * 1024
    # Only used with --transport streamable-http: clients must send "Authorization: Bearer <token>".
    bearer_token: str | None = field(default_factory=lambda: os.environ.get("T2I_BEARER_TOKEN"))


settings = Settings()
