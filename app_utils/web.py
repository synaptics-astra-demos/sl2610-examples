# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Shared web UI server: stream an app's annotated video and stats to a browser.

An app supplies ``open_stream``, a function returning a generator of
``(bgr_frame, stats)``. The generator owns the input (camera now, possibly
browser uploads later), so this module only deals with finished frames. It is
started when a browser connects and closed when it disconnects, so nothing
runs unless someone is watching. One viewer at a time.

Page URLs are relative, so the server can later sit behind HTTPS unchanged.
"""

from __future__ import annotations

import html
import logging
import socket
import struct
import threading
from collections.abc import Callable, Iterator

from flask import Flask, Response, jsonify
from werkzeug.serving import WSGIRequestHandler, make_server

logger = logging.getLogger(__name__)

# Network interfaces the board creates for its USB link.
USB_INTERFACE_PREFIXES = ("usb", "rndis", "ncm")

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  body { margin: 0; padding: 16px; background: #111; color: #ddd; font-family: sans-serif; text-align: center; }
  img { max-width: 100%; max-height: 75vh; background: #000; }
  #message { color: #e8b64c; min-height: 1.4em; }
  #stats { font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<p id="message">Connecting...</p>
<img id="video" alt="">
<p id="stats"></p>
<script>
  const video = document.getElementById("video");
  const message = document.getElementById("message");
  const stats = document.getElementById("stats");
  let live = false;

  function connect() {
    video.style.display = "";
    video.src = "video?t=" + Date.now();
    live = true;
    message.textContent = "";
  }
  video.onerror = () => {
    live = false;
    video.style.display = "none";
    stats.textContent = "";
    message.textContent = "In use by another viewer, or unavailable. Retrying...";
    setTimeout(connect, 3000);
  };
  setInterval(async () => {
    try {
      const status = await (await fetch("status", {cache: "no-store"})).json();
      if (status.error) message.textContent = status.error;
      if (live) stats.textContent = Object.entries(status.stats).map(([k, v]) => k + ": " + v).join("   |   ");
    } catch (e) {
      message.textContent = "Lost connection to the board.";
      stats.textContent = "";
    }
  }, 1000);
  connect();
</script>
</body>
</html>
"""


class _ViewerBody:
    """The video response body: holds the viewer slot and the stream until the response ends.

    Werkzeug can skip ``close()`` when a browser disconnects abruptly, so the
    same cleanup also runs when this object is garbage collected.
    """

    def __init__(self, stream, encode, viewer: threading.Lock):
        self._stream = stream
        self._encode = encode
        self._viewer = viewer
        self._closed = False

    def __iter__(self):
        yield from self._encode(self._stream)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._stream.close()
        finally:
            self._viewer.release()

    __del__ = close


def create_app(title: str, open_stream: Callable[[], Iterator], *, jpeg_quality: int = 80) -> Flask:
    app = Flask(__name__)
    viewer = threading.Lock()
    status = {"stats": {}, "error": None}

    def mjpeg(stream):
        import cv2

        try:
            for frame, stats in stream:
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if not ok:
                    continue
                status["stats"] = stats
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
            status["error"] = "The video stream ended."
        except Exception as exc:
            logger.exception("Video stream failed")
            status["error"] = f"{type(exc).__name__}: {exc}"

    @app.get("/")
    def index():
        return _PAGE.replace("__TITLE__", html.escape(title))

    @app.get("/status")
    def get_status():
        return jsonify(status)

    @app.get("/video")
    def video():
        if not viewer.acquire(blocking=False):
            return Response("In use by another viewer.", status=503)
        status.update(stats={}, error=None)
        body = _ViewerBody(open_stream(), mjpeg, viewer)
        return Response(body, mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def usb_addresses() -> list[str]:
    """IPv4 addresses of the board's USB network interfaces (Linux only)."""
    try:
        import fcntl
    except ImportError:
        return []

    addresses = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for _, name in socket.if_nameindex():
            if not name.startswith(USB_INTERFACE_PREFIXES):
                continue
            try:
                # SIOCGIFADDR: the interface's IPv4 address is at bytes 20-24.
                reply = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
            except OSError:
                continue  # interface has no address
            addresses.append(socket.inet_ntoa(reply[20:24]))
    return addresses


class _RequestHandler(WSGIRequestHandler):
    timeout = 10  # drop a viewer that vanished (cable pulled) so the next one can connect

    def log_request(self, code="-", size="-"):
        pass  # the status poll would otherwise log every second


def serve(app: Flask, host: str | None = None, port: int = 8080) -> None:
    """Serve ``app`` until Ctrl+C.

    Without ``host``, listen only on localhost (for ``adb forward``) and the
    USB network link, so the page isn't exposed on Wi-Fi or Ethernet.
    """
    if host:
        hosts = [host]
    else:
        usb = usb_addresses()
        hosts = ["127.0.0.1", *usb]
        if not usb:
            print("No USB network interface found; listening on localhost only. "
                  "Use `adb forward`, or pass --host <board-ip>.")

    servers = [make_server(h, port, app, threaded=True, request_handler=_RequestHandler) for h in hosts]
    for server in servers:
        server.daemon_threads = True
    for h in hosts:
        print(f"Web UI: http://{h}:{port}")
    print("Press Ctrl+C to stop.")
    for server in servers[1:]:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        print("Stopping.")
