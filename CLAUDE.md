# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An MCP server that lets an LLM create images from text (`render_image`) and edit existing images (`edit_image`) through the OpenAI Images API. Images are returned inline as JPEG and saved to `T2I_OUTPUT_DIR`.

## Commands

```bash
pip install -e ".[dev]"   # install with dev deps (pytest, ruff, pillow)
pytest                    # run all tests (OpenAI is faked, no network)
ruff check .              # lint (also runs in CI)
```

Debug commands call the *real* API at `low` quality and print the saved path:

```bash
text-to-image-mcp render "a red bicycle" --style photoreal
text-to-image-mcp edit path/to/image.jpg "make it snowy"
```

Interactive tool exploration:

```bash
npx @modelcontextprotocol/inspector text-to-image-mcp
```

CI (`.github/workflows/ci.yml`) runs `ruff check .` and `pytest -q` on Python 3.10/3.12/3.13 for every push/PR to `main`.

## Architecture

```
config.py → settings only (frozen dataclass from env vars), no dependencies
client.py → ImageClient (OpenAI calls, source loading, saving), Quota, STYLES, validation
server.py → MCP tools + CLI; wires client in as a lazy module-level singleton
```

- Uses the MCP Python SDK **2.x** (`mcp.server.mcpserver.MCPServer`, not the 1.x `FastMCP`).
- Tools return `[Image, str]` with `structured_output=False`, so the client gets an image block plus a text block holding the saved path.
- Model routing: `uses_images_api()` sends `gpt-image-*` to the Images API; other models (default `gpt-6.3-astra`) go through `responses.create` with the `image_generation` tool forced via `tool_choice`.
- `ImageError` is the user-facing error type. Provider exceptions are wrapped so the model sees the reason (content policy, billing).
- `Quota` persists a per-day counter in `<output_dir>/.usage.json`, so the limit survives restarts. It is taken *before* the API call.
- `edit_image` accepts a local path (restricted to .png/.jpg/.jpeg/.webp, max 20 MB) or an http(s) URL.
- HTTP mode (`--transport streamable-http`) is stateless JSON. A pure-ASGI `BearerAuth` wraps it when `T2I_BEARER_TOKEN` is set, and `main()` refuses a non-localhost host without a token.
- To swap providers, change only `ImageClient.render` / `ImageClient.edit`. Everything else depends only on JPEG bytes.
