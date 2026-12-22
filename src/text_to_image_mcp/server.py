"""MCP server exposing text-to-image rendering and image editing."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import Image, MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from .client import STYLES, ImageClient, ImageError, Rendered, build_prompt, validate
from .config import settings

INSTRUCTIONS = """\
Tools for creating images from text.

Tips:
- Write a detailed visual prompt: subject, setting, lighting, composition, camera/lens or art medium.
- Use `style` for a quick preset (photoreal, product, interior, cartoon, watercolor).
- Images are returned inline and saved to disk; the saved path is in the text result.
- Use edit_image to change an existing image (local file path or http(s) URL), e.g. a previous
  render's saved path.
- Each call costs money: don't render several variants unless the user asks.
"""

# Each call creates a new image (and costs money), so repeating it is not idempotent.
GENERATE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True
)
READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)

mcp = MCPServer(name="text-to-image", instructions=INSTRUCTIONS)
_client: ImageClient | None = None
_restricted = False  # set in HTTP mode: limits which sources edit_image may read


def client() -> ImageClient:
    global _client
    if _client is None:
        _client = ImageClient(settings, restricted=_restricted)
    return _client


def _result(r: Rendered) -> list[Any]:
    return [
        Image(data=r.data, format="jpeg"),
        f"Saved to: {r.path}\nModel: {r.model}\nPrompt: {r.prompt[:500]}",
    ]


Size = Annotated[str, Field(description="1024x1024 | 1536x1024 (landscape) | 1024x1536 (portrait) | auto")]
Quality = Annotated[str, Field(description="low | medium | high | auto (higher is slower and costs more)")]


@mcp.tool(annotations=GENERATE, structured_output=False)
async def render_image(
    prompt: Annotated[str, Field(description="Detailed description of the image to create")],
    size: Size = "1024x1024",
    quality: Quality = "medium",
    style: Annotated[str, Field(description=f"Preset: {' | '.join(STYLES)}")] = "none",
) -> list[Any]:
    """Render a photo or illustration from a text prompt. Returns the image and its saved path."""
    validate(size, quality, style)
    return _result(await client().render(build_prompt(prompt, style), size, quality))


@mcp.tool(annotations=GENERATE, structured_output=False)
async def edit_image(
    source: Annotated[str, Field(description="Local file path (PNG/JPEG/WebP) or http(s) URL")],
    prompt: Annotated[str, Field(description="What to change, e.g. 'make it night time'")],
    size: Size = "auto",
    quality: Quality = "medium",
) -> list[Any]:
    """Edit or restyle an existing image according to the prompt. Returns the new image and its path."""
    validate(size, quality)
    return _result(await client().edit(source, build_prompt(prompt, "none"), size, quality))


@mcp.tool(annotations=READ_ONLY, structured_output=False)
async def list_styles() -> dict[str, str]:
    """List the style presets and the text each one adds to the prompt."""
    return {k: v or "(no change)" for k, v in STYLES.items()}


# ---------- HTTP mode: bearer auth (pure ASGI so streaming responses are untouched) ----------
class BearerAuth:
    def __init__(self, app: Any, token: str):
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        import hmac

        from starlette.responses import JSONResponse

        if scope["type"] == "http":
            got = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(got, self.expected):
                await JSONResponse({"error": "unauthorized"}, status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def http_app(host: str) -> Any:
    global _restricted
    _restricted = True
    app = mcp.streamable_http_app(stateless_http=True, json_response=True, host=host)
    return BearerAuth(app, settings.bearer_token) if settings.bearer_token else app


def main() -> None:
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(prog="text-to-image-mcp", description="Text-to-image MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    sub = parser.add_subparsers(dest="cmd")
    r = sub.add_parser("render", help="Debug: render one image and print its path")
    r.add_argument("prompt")
    r.add_argument("--size", default="1024x1024")
    r.add_argument("--quality", default="low")
    r.add_argument("--style", default="none")
    e = sub.add_parser("edit", help="Debug: edit an image and print the new path")
    e.add_argument("source")
    e.add_argument("prompt")
    e.add_argument("--quality", default="low")
    args = parser.parse_args()

    if args.cmd:
        async def run() -> Rendered:
            if args.cmd == "render":
                validate(args.size, args.quality, args.style)
                return await client().render(build_prompt(args.prompt, args.style), args.size, args.quality)
            validate("auto", args.quality)
            return await client().edit(args.source, build_prompt(args.prompt, "none"), "auto", args.quality)

        try:
            print(asyncio.run(run()).path)
        except ImageError as err:
            raise SystemExit(f"error: {err}") from err
        return

    if args.transport == "stdio":
        mcp.run()
    else:
        import uvicorn

        if args.host not in ("127.0.0.1", "localhost") and not settings.bearer_token:
            raise SystemExit("Refusing to listen publicly without T2I_BEARER_TOKEN set.")
        uvicorn.run(http_app(args.host), host=args.host, port=args.port, proxy_headers=True)


if __name__ == "__main__":
    main()
