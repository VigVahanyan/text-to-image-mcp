import base64
import io
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from PIL import Image as PILImage

from text_to_image_mcp import client as client_mod
from text_to_image_mcp import server
from text_to_image_mcp.client import ImageClient, ImageError, Quota, build_prompt, slug, validate
from text_to_image_mcp.config import settings


def _jpeg() -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (32, 32), "red").save(buf, "JPEG")
    return buf.getvalue()


class FakeImages:
    def __init__(self):
        self.calls = []

    async def generate(self, **kw):
        self.calls.append(("generate", kw))
        return SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(_jpeg()).decode())])

    async def edit(self, **kw):
        self.calls.append(("edit", kw))
        return SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(_jpeg()).decode())])


@pytest.fixture
def fake(tmp_path, monkeypatch):
    s = replace(settings, api_key="test", output_dir=tmp_path, daily_limit=2)
    c = ImageClient(s)
    c.openai = SimpleNamespace(images=FakeImages())
    monkeypatch.setattr(server, "_client", c)
    return c


def test_validate():
    validate("1024x1024", "low", "photoreal")
    with pytest.raises(ImageError):
        validate("999x999", "low")
    with pytest.raises(ImageError):
        validate("auto", "ultra")
    with pytest.raises(ImageError):
        validate("auto", "low", "neon")


def test_build_prompt_and_slug():
    assert build_prompt("  a cat ", "none") == "a cat"
    assert "Photorealistic" in build_prompt("a cat", "photoreal")
    with pytest.raises(ImageError):
        build_prompt("   ", "none")
    assert slug("Sunlit Yerevan balcony, apricots!") == "sunlit-yerevan-balcony-apricots"


def test_quota(tmp_path):
    q = Quota(tmp_path, 2)
    q.take()
    q.take()
    with pytest.raises(ImageError):
        q.take()
    assert Quota(tmp_path, 2).file.exists()  # persisted


async def test_render_saves_file(fake, tmp_path):
    r = await fake.render("a red square", "1024x1024", "low")
    assert r.path.parent == tmp_path and r.path.read_bytes() == r.data
    assert fake.openai.images.calls[0][1]["output_format"] == "jpeg"


async def test_edit_local_file(fake, tmp_path):
    src = tmp_path / "in.jpg"
    src.write_bytes(_jpeg())
    r = await fake.edit(str(src), "make it blue", "auto", "low")
    assert r.path.exists()
    kind, kw = fake.openai.images.calls[0]
    assert kind == "edit" and kw["image"][2] == "image/jpeg"


async def test_edit_rejects_non_image(fake, tmp_path):
    bad = tmp_path / "secret.txt"
    bad.write_text("x")
    with pytest.raises(ImageError):
        await fake.load_source(str(bad))


async def test_mcp_tool_returns_image_and_path(fake):
    result = await server.mcp.call_tool("render_image", {"prompt": "a red square", "style": "cartoon"})
    blocks = result if isinstance(result, list) else getattr(result, "content", result)
    if isinstance(blocks, tuple):
        blocks = blocks[0]
    types = [b.type for b in blocks]
    assert types == ["image", "text"]
    assert "Saved to:" in blocks[1].text


def test_missing_api_key():
    with pytest.raises(ImageError):
        ImageClient(replace(settings, api_key=None))


def test_styles_listed():
    assert "photoreal" in client_mod.STYLES


async def test_error_message_reaches_client(fake):
    with pytest.raises(Exception) as ei:
        await server.mcp.call_tool("render_image", {"prompt": "x", "size": "bad"})
    assert "size must be one of" in str(ei.value)


async def test_edit_image_tool(fake, tmp_path):
    src = tmp_path / "in.jpg"
    src.write_bytes(_jpeg())
    result = await server.mcp.call_tool("edit_image", {"source": str(src), "prompt": "make it blue"})
    assert [b.type for b in result.content] == ["image", "text"]
    assert "Saved to:" in result.content[1].text
    assert fake.openai.images.calls[0][0] == "edit"


async def test_list_styles_tool():
    result = await server.mcp.call_tool("list_styles", {})
    text = "".join(b.text for b in result.content)
    assert all(style in text for style in client_mod.STYLES)


async def test_every_tool_declares_all_hints():
    # (read_only, destructive, idempotent, open_world)
    expected = {
        "render_image": (False, False, False, True),
        "edit_image": (False, False, False, True),
        "list_styles": (True, False, True, False),
    }
    actual = {}
    for tool in await server.mcp.list_tools():
        a = tool.annotations
        actual[tool.name] = (a.read_only_hint, a.destructive_hint, a.idempotent_hint, a.open_world_hint)
    assert actual == expected


def test_save_never_overwrites(fake, monkeypatch):
    monkeypatch.setattr(client_mod.time, "strftime", lambda _: "20260101-000000")
    paths = [fake._save(data, "same prompt").path for data in (b"1", b"2", b"3")]
    assert [p.read_bytes() for p in paths] == [b"1", b"2", b"3"]


@pytest.fixture
def web():
    """Local HTTP server: /img, /big (endless until the client hangs up), /to-internal, /loop."""
    seen = SimpleNamespace(hosts=[], sent=0, url="")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.hosts.append(self.headers["Host"])
            target = {"/to-internal": "http://127.0.0.1:1/img", "/loop": "/loop"}.get(self.path)
            self.send_response(302 if target else 200)
            if target:
                self.send_header("Location", target)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            if self.path == "/img":
                self.wfile.write(_jpeg())
            try:
                while self.path == "/big" and seen.sent < 200 * 1024 * 1024:
                    seen.sent += self.wfile.write(b"x" * 65536)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    seen.port = srv.server_port
    seen.url = f"http://127.0.0.1:{srv.server_port}"
    yield seen
    srv.shutdown()
    srv.server_close()


async def test_download_url(fake, web):
    _, data, mime = await fake.load_source(web.url + "/img")
    assert (data, mime) == (_jpeg(), "image/jpeg")


async def test_download_stops_at_size_limit(fake, web):
    fake.s = replace(fake.s, max_source_bytes=1024 * 1024)
    with pytest.raises(ImageError, match="larger than 1 MB"):
        await fake.load_source(web.url + "/big")
    assert web.sent < 50 * 1024 * 1024  # hung up early instead of downloading all 200 MB


async def test_download_redirect_loop(fake, web):
    with pytest.raises(ImageError, match="too many redirects"):
        await fake.load_source(web.url + "/loop")


async def test_restricted_local_files(fake, tmp_path):
    fake.restricted = True
    out = tmp_path / "out"
    out.mkdir()
    fake.s = replace(fake.s, output_dir=out)
    outside = tmp_path / "private.jpg"
    outside.write_bytes(_jpeg())
    (out / "link.jpg").symlink_to(outside)
    for source in (outside, out / ".." / "private.jpg", out / "link.jpg"):
        with pytest.raises(ImageError, match="saved by this server"):
            await fake.load_source(str(source))
    saved = fake._save(_jpeg(), "mine").path
    assert (await fake.load_source(str(saved)))[1] == _jpeg()


async def test_restricted_blocks_internal_urls(fake, web):
    fake.restricted = True
    for url in (web.url + "/img", f"http://localhost:{web.port}/img", "http://169.254.169.254/x"):
        with pytest.raises(ImageError, match="public internet address"):
            await fake.load_source(url)
    assert web.hosts == []


async def test_restricted_pins_ip_and_checks_redirects(fake, web, monkeypatch):
    fake.restricted = True
    real = client_mod.resolve_public

    async def resolve(host, port):
        return "127.0.0.1" if host == "images.test" else await real(host, port)

    monkeypatch.setattr(client_mod, "resolve_public", resolve)
    base = f"http://images.test:{web.port}"
    assert (await fake.load_source(base + "/img"))[1] == _jpeg()
    assert web.hosts == [f"images.test:{web.port}"]
    with pytest.raises(ImageError, match="public internet address"):
        await fake.load_source(base + "/to-internal")


@pytest.mark.parametrize(
    ("address", "public"),
    [
        ("8.8.8.8", True),
        ("2606:4700:4700::1111", True),
        ("10.0.0.1", False),
        ("100.64.0.1", False),
        ("0.0.0.0", False),
        ("224.0.0.1", False),
        ("::1", False),
        ("fe80::1%eth0", False),
        ("::ffff:127.0.0.1", False),
        ("64:ff9b::7f00:1", False),
        ("2002:7f00:1::", False),
    ],
)
def test_is_public_ip(address, public):
    assert client_mod.is_public_ip(address) is public


def test_http_mode_restricts_sources(monkeypatch):
    monkeypatch.setattr(server, "_client", None)
    monkeypatch.setattr(server, "_restricted", False)
    monkeypatch.setattr(server, "settings", replace(settings, api_key="test"))
    assert server.client().restricted is False
    monkeypatch.setattr(server, "_client", None)
    server.http_app("127.0.0.1")
    assert server.client().restricted is True
