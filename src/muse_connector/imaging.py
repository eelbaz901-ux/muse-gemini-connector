"""Deterministic image edits for product photos.

Nothing here regenerates the product. A segmentation model returns a mask, and
the original pixels are composited onto the store background, so the garment
cannot be reshaped, recoloured or smoothed by a generative model.
"""

import io
import json
import time
import urllib.error
import urllib.request
import uuid

from PIL import Image, ImageFilter

SPACE = "not-lain-background-removal"
CREAM = (250, 247, 242)
PRESETS = ("remove_background", "unify_background_cream", "crop_4x5", "square_thumb")


class EditError(Exception):
    """An edit that could not be done cleanly; carries a human explanation."""


def _multipart(field: str, filename: str, data: bytes, mime: str) -> tuple[bytes, str]:
    boundary = "----museconnector" + uuid.uuid4().hex
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode(),
        f"Content-Type: {mime}\r\n\r\n".encode(),
        data,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    return body, f"multipart/form-data; boundary={boundary}"


def _request(url: str, data: bytes | None = None, headers: dict | None = None, timeout: int = 180) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read()[:300].decode("utf-8", "replace")
        raise EditError(f"segmenter returned HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise EditError(f"segmenter unreachable: {e.reason}") from e


def _upload(image_bytes: bytes, filename: str, token: str) -> str:
    body, ctype = _multipart("files", filename, image_bytes, "application/octet-stream")
    headers = {"Content-Type": ctype}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    raw = _request(f"https://{SPACE}.hf.space/gradio_api/upload", body, headers)
    paths = json.loads(raw)
    if not isinstance(paths, list) or not paths:
        raise EditError("segmenter rejected the upload")
    return paths[0]


def _call(path: str, token: str, timeout: int = 180) -> list:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload = json.dumps({"data": [{"path": path, "url": None, "meta": {"_type": "gradio.FileData"}}]}).encode()
    raw = _request(f"https://{SPACE}.hf.space/gradio_api/call/image", payload, headers)
    event = json.loads(raw).get("event_id")
    if not event:
        raise EditError("segmenter did not start a job")

    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    stream = _request(f"https://{SPACE}.hf.space/gradio_api/call/image/{event}", None, headers, timeout).decode(
        "utf-8", "replace"
    )
    out = None
    for line in stream.splitlines():
        if line.startswith("data: "):
            out = line[6:]
        elif line.startswith("event: error"):
            pass
    if out is None:
        raise EditError("segmenter returned nothing")
    parsed = json.loads(out)
    if isinstance(parsed, dict) and parsed.get("error"):
        raise EditError(f"segmenter refused the job: {str(parsed['error'])[:200]}")
    if not isinstance(parsed, list) or not parsed:
        raise EditError("segmenter returned an unexpected shape")
    return parsed


def _download(url: str, token: str) -> bytes:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return _request(url, None, headers, 120)


def _collect_files(node, acc):
    if isinstance(node, dict):
        if node.get("url") and str(node.get("url")).startswith("http"):
            acc.append(node["url"])
        for v in node.values():
            _collect_files(v, acc)
    elif isinstance(node, list):
        for v in node:
            _collect_files(v, acc)
    return acc


def cut_out(image_bytes: bytes, filename: str, token: str) -> Image.Image:
    """Return an RGBA image with the product cut out. Raises EditError."""
    path = _upload(image_bytes, filename, token)
    files = _collect_files(_call(path, token), [])
    if not files:
        raise EditError("segmenter produced no image")
    best = None
    for url in files:
        try:
            candidate = Image.open(io.BytesIO(_download(url, token)))
        except Exception:  # noqa: BLE001
            continue
        candidate.load()
        if candidate.mode in ("RGBA", "LA") or "transparency" in candidate.info:
            best = candidate.convert("RGBA")
            break
    if best is None:
        raise EditError("segmenter returned no cut-out with transparency")
    return best


def mask_quality(rgba: Image.Image) -> tuple[bool, str]:
    """Reject a cut that clearly went wrong. Returns (ok, reason)."""
    alpha = rgba.split()[3]
    total = rgba.width * rgba.height
    hist = alpha.histogram()
    opaque = sum(hist[200:])
    solid = sum(hist[250:])
    if opaque / total < 0.02:
        return False, "the cut removed almost the whole photo"
    if solid / total > 0.985:
        return False, "the model found no subject to cut out"
    if rgba.width < 120 or rgba.height < 120:
        return False, "the source photo is too small to cut cleanly"
    return True, ""


def _shadow(cut: Image.Image) -> Image.Image:
    w, h = cut.size
    alpha = cut.split()[3].point(lambda a: int(a * 0.32))
    shadow = Image.new("RGBA", cut.size, (70, 55, 40, 0))
    shadow.putalpha(alpha)
    return shadow.filter(ImageFilter.GaussianBlur(radius=max(3, int(min(w, h) * 0.018))))


def on_cream(cut: Image.Image) -> Image.Image:
    """Composite a cut-out onto the store cream with a soft, light shadow."""
    w, h = cut.size
    pad = max(8, int(min(w, h) * 0.06))
    canvas = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), CREAM + (255,))
    canvas.alpha_composite(_shadow(cut), (pad + int(pad * 0.15), pad + int(pad * 0.3)))
    canvas.alpha_composite(cut, (pad, pad))
    return canvas.convert("RGB")


def pad_to_ratio(img: Image.Image, ratio: float = 4 / 5) -> Image.Image:
    """Pad (never crop) to a ratio so the whole garment stays in frame."""
    w, h = img.size
    target_w = w
    target_h = int(round(w / ratio))
    if target_h < h:
        target_h = h
        target_w = int(round(h * ratio))
    canvas = Image.new("RGB", (target_w, target_h), CREAM)
    canvas.paste(img, ((target_w - w) // 2, (target_h - h) // 2))
    return canvas


def square(img: Image.Image, size: int = 600) -> Image.Image:
    side = max(img.size)
    canvas = Image.new("RGB", (side, side), CREAM)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas.resize((size, size), Image.LANCZOS)


def encode(img: Image.Image, fmt: str = "JPEG") -> tuple[bytes, str, str]:
    buf = io.BytesIO()
    if fmt == "PNG":
        img.save(buf, "PNG", optimize=True)
        return buf.getvalue(), "png", "image/png"
    img.save(buf, "JPEG", quality=92, optimize=True, progressive=True)
    return buf.getvalue(), "jpg", "image/jpeg"


def infer_preset(instruction: str) -> str:
    text = (instruction or "").lower()
    if "square" in text or "thumbnail" in text or "مربع" in text:
        return "square_thumb"
    if "4:5" in text or "crop" in text or "قص" in text:
        return "crop_4x5"
    if "background" in text or "خلفي" in text or "cream" in text or "كريمي" in text:
        return "remove_background"
    return "remove_background"


def stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
