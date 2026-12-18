import base64
import io
from dataclasses import replace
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
