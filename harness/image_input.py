"""Explicit image attachments; clipboard access does not depend on the terminal."""
from __future__ import annotations

import base64
import binascii
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MAX_IMAGE_BYTES = 10 * 1024 * 1024

_MAC_CLIPBOARD = """
ObjC.import('AppKit');
const image = $.NSImage.alloc.initWithPasteboard($.NSPasteboard.generalPasteboard);
if (!image.isNil()) {
    const bitmap = $.NSBitmapImageRep.imageRepWithData(image.TIFFRepresentation);
    if (!bitmap.isNil()) {
        const png = bitmap.representationUsingTypeProperties(4, $.NSDictionary.dictionary);
        if (!png.isNil() && png.length <= 10485760) {
            ObjC.unwrap(png.base64EncodedStringWithOptions(0));
        }
    }
}
"""


@dataclass(frozen=True)
class ImageAttachment:
    media_type: str
    data: bytes

    @property
    def base64_data(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{self.base64_data}"


def _image(data: bytes) -> ImageAttachment:
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Images must be 10 MiB or smaller.")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        media_type = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        media_type = "image/jpeg"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        media_type = "image/webp"
    else:
        raise ValueError("Expected a PNG, JPEG, or WebP image.")
    return ImageAttachment(media_type, data)


def read_image_file(path: Path) -> ImageAttachment:
    if not path.is_file():
        raise ValueError("Image path must point to a regular file.")
    with path.open("rb") as src:
        return _image(src.read(MAX_IMAGE_BYTES + 1))


def _clipboard_output(args: list[str]) -> bytes:
    try:
        result = subprocess.run(args, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return b""
    return result.stdout if result.returncode == 0 else b""


def read_clipboard_image() -> ImageAttachment:
    hint = "Use /image <path> to attach a file instead."
    if sys.platform == "darwin":
        encoded = _clipboard_output(["osascript", "-l", "JavaScript", "-e", _MAC_CLIPBOARD])
        try:
            data = base64.b64decode(encoded.strip(), validate=True)
        except binascii.Error:
            data = b""
        if data:
            return _image(data)
    elif sys.platform.startswith("linux"):
        commands = []
        if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
            commands.append(["wl-paste", "--no-newline", "--type"])
        if os.environ.get("DISPLAY") and shutil.which("xclip"):
            commands.append(["xclip", "-selection", "clipboard", "-out", "-target"])
        if not commands:
            raise ValueError(f"Clipboard images need wl-paste (Wayland) or xclip (X11). {hint}")
        for command in commands:
            for media_type in ("image/png", "image/jpeg", "image/webp"):
                data = _clipboard_output([*command, media_type])
                if data:
                    return _image(data)
    else:
        raise ValueError(f"Clipboard images are not supported on this OS. {hint}")
    raise ValueError(f"No readable clipboard image (10 MiB limit). {hint}")
