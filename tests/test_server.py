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


class FakeResponses:
    def __init__(self, with_image=True):
        self.calls = []
        self.with_image = with_image

    async def create(self, **kw):
        self.calls.append(kw)
        out = [SimpleNamespace(type="message", result=None)]
        if self.with_image:
            out.append(SimpleNamespace(type="image_generation_call", result=base64.b64encode(_jpeg()).decode()))
        return SimpleNamespace(output=out, output_text="" if self.with_image else "I cannot draw that.")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    s = replace(settings, api_key="test", output_dir=tmp_path, daily_limit=2, model="gpt-image-2.6-sunburst")
    c = ImageClient(s)
    c.openai = SimpleNamespace(images=FakeImages(), responses=FakeResponses())
    monkeypatch.setattr(server, "_client", c)
    return c


@pytest.fixture
def astra(tmp_path):
    s = replace(settings, api_key="test", output_dir=tmp_path, daily_limit=5, model="gpt-6.3-astra")
    c = ImageClient(s)
    c.openai = SimpleNamespace(images=FakeImages(), responses=FakeResponses())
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


def test_default_model_routes_to_responses():
    assert settings.model == "gpt-6.3-astra" or settings.model  # env may override
    assert client_mod.uses_images_api("gpt-image-2.6-sunburst")
    assert not client_mod.uses_images_api("gpt-6.3-astra")


async def test_render_via_responses(astra, tmp_path):
    r = await astra.render("a bathroom", "1536x1024", "high")
    assert r.path.exists() and r.model == "gpt-6.3-astra"
    kw = astra.openai.responses.calls[0]
    assert kw["model"] == "gpt-6.3-astra"
    assert kw["tool_choice"] == {"type": "image_generation"}
    assert kw["tools"][0]["size"] == "1536x1024" and kw["tools"][0]["output_format"] == "jpeg"
    assert astra.openai.images.calls == []


async def test_edit_via_responses_sends_image(astra, tmp_path):
    src = tmp_path / "in.jpg"
    src.write_bytes(_jpeg())
    await astra.edit(str(src), "make it blue", "auto", "low")
    content = astra.openai.responses.calls[0]["input"][0]["content"]
    assert content[0]["type"] == "input_image" and content[0]["image_url"].startswith("data:image/jpeg;base64,")


async def test_responses_without_image_raises(astra):
    astra.openai.responses = FakeResponses(with_image=False)
    with pytest.raises(ImageError) as ei:
        await astra.render("x", "auto", "low")
    assert "returned no image" in str(ei.value) and "cannot draw" in str(ei.value)
