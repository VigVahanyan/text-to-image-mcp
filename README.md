# text-to-image-mcp

An [MCP](https://modelcontextprotocol.io) server that lets Claude (or any MCP client) **create images from text** and **edit existing images**. The model writes the prompt, the server calls the image API, and the picture is shown in the chat and saved on your disk.

## What you can ask

- "Render a photoreal image of a sunlit Yerevan balcony with apricot trees, golden hour."
- "Make a cartoon illustration of a pig and a crow for a kids' story, landscape."
- "Take `~/Pictures/living-room.jpg` and restyle it as a Scandinavian interior."
- "Edit the last image: make it night time with warm window light."

## Tools

| Tool | Description |
|---|---|
| `render_image` | Text → image. `size` (`1024x1024`, `1536x1024`, `1024x1536`, `auto`), `quality` (`low`/`medium`/`high`/`auto`), `style` preset. |
| `edit_image` | Edits an image from a **local file path** or an **http(s) URL** following a prompt. Pass a previous render's saved path to iterate on it. |
| `list_styles` | Lists the style presets: `none`, `photoreal`, `product`, `interior`, `cartoon`, `watercolor`. |

Every image comes back inline (JPEG) together with the path where it was saved, `~/Pictures/text-to-image-mcp/` by default.

## Installation

Requires Python 3.10+ and an OpenAI API key. The easiest way is [uv](https://docs.astral.sh/uv/):

```bash
uvx --from git+https://github.com/<your-username>/text-to-image-mcp text-to-image-mcp --help
```

Or install it locally:

```bash
git clone https://github.com/<your-username>/text-to-image-mcp
cd text-to-image-mcp
pip install -e .
```

### Claude Desktop

Add this to `claude_desktop_config.json` (Settings → Developer → Edit Config) next to your other servers, then restart Claude:

```json
{
  "mcpServers": {
    "text-to-image": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/<your-username>/text-to-image-mcp", "text-to-image-mcp"],
      "env": {
        "OPENAI_API_KEY": "sk-...",
        "T2I_DAILY_LIMIT": "50"
      }
    }
  }
}
```

For a local checkout, use `"command": "/full/path/to/text-to-image-mcp/.venv/bin/text-to-image-mcp"` with no `args`.

### Claude Code

```bash
claude mcp add text-to-image -e OPENAI_API_KEY=sk-... -- \
  uvx --from git+https://github.com/<your-username>/text-to-image-mcp text-to-image-mcp
```

### Remote (HTTP) mode

```bash
text-to-image-mcp --transport streamable-http --host 127.0.0.1 --port 8000
# MCP endpoint: http://127.0.0.1:8000/mcp
```

To serve on a public interface (for a claude.ai custom connector behind HTTPS on port 443), set `T2I_BEARER_TOKEN`. The server then requires `Authorization: Bearer <token>` and refuses to bind publicly without it.

## Configuration

All settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | (required) | OpenAI API key. |
| `T2I_MODEL` | `gpt-6.3-astra` | Model. `gpt-image-*` models call the Images API directly (`gpt-image-2.6-sunburst`, or `gpt-image-2.6-flare` for faster and cheaper); any other model, such as `gpt-6.3-astra`, renders through the Responses API `image_generation` tool. |
| `T2I_IMAGE_MODEL` | (empty) | Optional GPT Image model the Responses tool should use, e.g. `gpt-image-2.6-sunburst`. Empty lets OpenAI choose. |
| `T2I_OUTPUT_DIR` | `~/Pictures/text-to-image-mcp` | Where images are saved. |
| `T2I_DAILY_LIMIT` | `50` | Max images per day (counted in `.usage.json` in the output dir); `0` = unlimited. |
| `T2I_JPEG_QUALITY` | `85` | JPEG compression of returned images. |
| `T2I_TIMEOUT` | `180` | API timeout in seconds. |
| `T2I_BEARER_TOKEN` | (none) | Required token for HTTP mode on a public host. |

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .

# Debug commands call the real API (cheap 'low' quality) and print the saved path:
text-to-image-mcp render "a red bicycle on a cobblestone street" --style photoreal
text-to-image-mcp edit ~/Pictures/text-to-image-mcp/<file>.jpg "make it snowy"
```

Explore the tools interactively with the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector text-to-image-mcp
```

### How it works

```
src/text_to_image_mcp/
├── server.py    # MCP tools + CLI entry point (stdio / streamable-http, debug commands)
├── client.py    # OpenAI Images calls, source loading, saving, daily quota, style presets
└── config.py    # environment-based settings
```

To switch providers (Replicate, fal.ai, Stability, Imagen), change `ImageClient.render` and `ImageClient.edit` in `client.py`. The tools only depend on getting JPEG bytes back.

## License

[MIT](LICENSE)
