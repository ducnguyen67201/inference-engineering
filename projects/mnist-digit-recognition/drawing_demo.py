"""Serve the digit lab and run the notebook's CNN on single-digit images."""

import argparse
import io
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torchvision.datasets import MNIST

from digit_model import load_model, normalize_pixels


PROJECT = Path(__file__).resolve().parent
DEFAULT_PORT = 8870
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
CHECK_FRAME_SIZE = (640, 360)
# Coordinates when a check is centered under the scanner.
CHECK_MARK = (403, 195)
CHECK_SCAN_RADIUS = 58
CHECK_DIGIT_BOXES = ((421, 155, 453, 187), (462, 155, 494, 187), (503, 155, 535, 187))


def prepare_digit(image):
    """Turn a drawing or a single-digit photo into an MNIST-style image."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    paper = Image.new("RGBA", image.size, "white")
    gray = Image.alpha_composite(paper, image).convert("L")
    gray.thumbnail((512, 512), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32) / 255.0

    # Estimate the background using the edges. This handles ink of either polarity.
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    contrast = np.abs(pixels - np.median(border))
    peak = float(contrast.max())
    if peak < 0.18:
        return None
    ink = contrast >= max(0.14, 0.22 * peak)
    rows, cols = np.nonzero(ink)
    if rows.size < 4:
        return None

    # Crop around the stroke and fit it into MNIST's roughly 20 x 20 ink region.
    contrast[contrast < 0.07] = 0
    cropped = contrast[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    stroke = Image.fromarray(np.round(cropped / peak * 255).astype(np.uint8))
    scale = 20 / max(stroke.size)
    width, height = (max(1, round(side * scale)) for side in stroke.size)
    stroke = stroke.resize((width, height), Image.Resampling.LANCZOS)

    # Center the ink by its brightness-weighted center of mass.
    weights = np.asarray(stroke, dtype=np.float32)
    mass = weights.sum()
    if mass == 0:
        return None
    cx = weights.sum(axis=0) @ np.arange(width) / mass
    cy = weights.sum(axis=1) @ np.arange(height) / mass
    left = min(28 - width, max(0, round(13.5 - cx)))
    top = min(28 - height, max(0, round(13.5 - cy)))
    centered = Image.new("L", (28, 28))
    centered.paste(stroke, (left, top))
    return torch.from_numpy(np.asarray(centered, dtype=np.float32) / 255)


@torch.inference_mode()
def recognize(model, image):
    pixels = prepare_digit(image)
    if pixels is None:
        return {"digit": None, "probabilities": [0.0] * 10, "input": None, "features": []}

    logits, activations = model.forward_with_features(normalize_pixels(pixels[None, None]))
    probabilities = logits.softmax(dim=1)[0]
    features = []
    for name, activation in zip(("Conv 1 + ReLU", "Conv 2 + ReLU"), activations):
        maps = activation[0]
        display_maps = maps / maps.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        features.append({
            "name": name,
            "shape": list(maps.shape),
            "maps": (1000 * display_maps).round().div(1000).tolist(),
        })
    return {
        "digit": int(probabilities.argmax()),
        "probabilities": probabilities.tolist(),
        "input": pixels.tolist(),
        "features": features,
    }


def scan_check(model, image):
    """Locate the demo check's registration mark and read its amount."""
    frame = image.resize(CHECK_FRAME_SIZE, Image.Resampling.BILINEAR)
    mark_x, mark_y = CHECK_MARK
    # Include the full printed mark when its center is at the edge of the scan.
    margin = CHECK_SCAN_RADIUS + 8
    row = frame.crop((mark_x - margin, mark_y, mark_x + margin + 1, mark_y + 1))
    red, green, blue = np.asarray(row.convert("RGB"), dtype=np.int16)[0].T
    mark_pixels = np.flatnonzero((red > 115) & (blue > 130) & (red - green > 45) & (blue - green > 45))
    if len(mark_pixels) < 5:
        return {"amount": None, "digits": []}
    shift = round((int(mark_pixels[0]) + int(mark_pixels[-1])) / 2) - margin
    if abs(shift) > CHECK_SCAN_RADIUS:
        return {"amount": None, "digits": []}

    results = [
        recognize(model, frame.crop((left + shift, top, right + shift, bottom)))
        for left, top, right, bottom in CHECK_DIGIT_BOXES
    ]
    digits = [result["digit"] for result in results]
    if None in digits:
        return {"amount": None, "digits": []}

    dollars, first_cent, second_cent = digits
    amount = f"${dollars}.{first_cent}{second_cent}"
    # Keep the first digit's model input and activations visible for inspection.
    return {**results[0], "amount": amount, "digits": digits}


def build_server(port):
    model = load_model(PROJECT / "artifacts" / "mnist-cnn.pt")
    examples = MNIST(PROJECT / "data", train=False, download=False)
    sample_indices = [int((examples.targets == digit).nonzero()[0]) for digit in range(10)]
    page = (PROJECT / "drawing-pad.html").read_bytes()
    clips = {
        "/demo-video": (PROJECT / "assets" / "mnist-demo.mp4").read_bytes(),
        "/check-video": (PROJECT / "assets" / "check-scanner.mp4").read_bytes(),
    }

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, content_type, body, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # The pad may cancel an outdated request while drawing.
                pass

        def send_json(self, status, data):
            self.send_bytes(status, "application/json", json.dumps(data).encode())

        def send_video(self, clip):
            # Browsers request byte ranges while opening and seeking in MP4 files.
            headers = {"Accept-Ranges": "bytes"}
            size = len(clip)
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if match is None or not any(match.groups()):
                self.send_bytes(200, "video/mp4", clip, headers)
                return

            first, last = match.groups()
            if first:
                start = int(first)
                end = min(int(last), size - 1) if last else size - 1
            else:
                start = max(size - int(last), 0)
                end = size - 1
            if start > end:
                headers["Content-Range"] = f"bytes */{size}"
                self.send_bytes(416, "video/mp4", b"", headers)
                return

            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            self.send_bytes(206, "video/mp4", clip[start:end + 1], headers)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                self.send_bytes(200, "text/html; charset=utf-8", page)
            elif url.path in clips:
                self.send_video(clips[url.path])
            elif url.path == "/example":
                digit = parse_qs(url.query).get("digit", [""])[0]
                if len(digit) != 1 or digit not in "0123456789":
                    self.send_json(400, {"error": "Choose a digit from 0 to 9."})
                    return
                image, _ = examples[sample_indices[int(digit)]]
                output = io.BytesIO()
                image.save(output, format="PNG")
                self.send_bytes(200, "image/png", output.getvalue())
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self):
            predictors = {"/predict": recognize, "/scan-check": scan_check}
            predictor = predictors.get(self.path)
            if predictor is None:
                self.send_json(404, {"error": "Page not found."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length > MAX_UPLOAD_BYTES:
                self.send_json(413, {"error": "Choose an image smaller than 8 MB."})
                return
            if length <= 0:
                self.send_json(400, {"error": "Choose an image or draw a digit."})
                return
            try:
                with Image.open(io.BytesIO(self.rfile.read(length))) as image:
                    if image.width * image.height > 16_000_000:
                        self.send_json(413, {"error": "Choose a smaller image (up to 16 megapixels)."})
                        return
                    result = predictor(model, image)
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
                self.send_json(400, {"error": "Could not read this image. Try a PNG or JPEG."})
                return
            self.send_json(200, result)

        def log_message(self, format, *args):
            # Keep frequent prediction requests out of the notebook output.
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def start_demo(port=0):
    """Start an available loopback port from a Jupyter kernel."""
    server = build_server(port)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with build_server(args.port) as server:
        print(f"Drawing pad running at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
