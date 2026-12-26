"""Built-in action behind the manifest-only image generation example."""
from __future__ import annotations

import base64
import binascii
import http.client
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .ui import strip_ansi

_MAX_RESPONSE = 24 * 1024 * 1024
_MAX_ERROR_RESPONSE = 16 * 1024


def _error_output(response: http.client.HTTPResponse) -> str:
    fallback = f"Image generation failed (HTTP {response.status})."
    try:
        raw = response.read(_MAX_ERROR_RESPONSE + 1)
        if len(raw) > _MAX_ERROR_RESPONSE:
            return fallback
        message = json.loads(raw)["error"]["message"]
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        return fallback
    if not isinstance(message, str):
        return fallback
    text = "".join(c for c in strip_ansi(message) if c.isprintable() or c in "\n\t")
    return text.strip() or fallback


def generate_image(root: Path, arguments: dict[str, Any], *, model: str) -> tuple[str, bool]:
    prompt = arguments.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return "Image generation requires a nonblank prompt.", True
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return "Set OPENAI_API_KEY to use image generation.", True

    request = json.dumps({
        "model": model, "prompt": prompt,
        "size": "1024x1024", "output_format": "png",
    }).encode("utf-8")
    connection = http.client.HTTPSConnection("api.openai.com", timeout=110)
    try:
        connection.request("POST", "/v1/images/generations", body=request, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        })
        response = connection.getresponse()
        if response.status != 200:
            return _error_output(response), True
        raw = response.read(_MAX_RESPONSE + 1)
    except (OSError, ValueError, http.client.HTTPException):
        return "Could not complete the image generation request.", True
    finally:
        connection.close()

    if len(raw) > _MAX_RESPONSE:
        return "The image generation response exceeded the size limit.", True
    try:
        image = base64.b64decode(json.loads(raw)["data"][0]["b64_json"], validate=True)
    except (ValueError, TypeError, KeyError, IndexError, binascii.Error):
        return "The image service returned invalid image data.", True
    if not image.startswith(b"\x89PNG\r\n\x1a\n"):
        return "The image service did not return a PNG.", True

    output = None
    try:
        with tempfile.NamedTemporaryFile(prefix="generated-image-", suffix=".png",
                                         dir=root, delete=False) as stream:
            output = Path(stream.name)
            stream.write(image)
    except OSError:
        if output is not None:
            try:
                output.unlink(missing_ok=True)
            except OSError:
                pass
        return "Could not save the generated image in the workspace.", True
    return f"Saved image to {output.name}", False
