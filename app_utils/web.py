# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Shared web UI server: show an app's video, text and controls in a browser.

A vision app supplies ``open_stream``, a function returning a generator of
``(bgr_frame, stats)``. The generator owns the input (camera now, possibly
browser uploads later), so this module only deals with finished frames. It is
started when a browser connects and closed when it disconnects, so nothing
runs unless someone is watching. One viewer at a time.

An app can also publish text through a ``WebState`` (named text fields and a
log) and offer ``controls`` (buttons, text boxes, drop-downs). Each use of a
control calls ``on_action(control_id, value)`` and shows the message it
returns. Text-only apps pass no ``open_stream``.

Page URLs are relative, so the server can later sit behind HTTPS unchanged.
"""

from __future__ import annotations

import html
import json
import logging
import socket
import struct
import threading
from collections.abc import Callable, Iterator

from flask import Flask, Response, jsonify, request
from werkzeug.serving import WSGIRequestHandler, make_server

logger = logging.getLogger(__name__)

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  body { margin: 0; padding: 16px; background: #111; color: #ddd; font-family: sans-serif; text-align: center; }
  main { max-width: 900px; margin: 0 auto; }
  img { max-width: 100%; max-height: 65vh; background: #000; }
  #message { color: #e8b64c; min-height: 1.4em; }
  #stats { font-variant-numeric: tabular-nums; }
  #controls { display: flex; flex-wrap: wrap; gap: 12px; justify-content: center; margin: 12px 0; }
  .control { display: flex; gap: 6px; align-items: center; }
  .control input[type=text] { width: 22em; max-width: 60vw; }
  button, input, select { font: inherit; padding: 6px 12px; background: #222; color: #ddd; border: 1px solid #555; border-radius: 4px; }
  button:enabled { cursor: pointer; }
  button:disabled, input:disabled, select:disabled { opacity: .5; }
  .field, .entry { text-align: left; background: #1b1b1b; border-radius: 6px; padding: 8px 12px; margin: 8px 0; white-space: pre-wrap; overflow-wrap: anywhere; }
  .field h3 { margin: 0 0 4px; font-size: .8em; color: #999; text-transform: uppercase; letter-spacing: .05em; }
  .entry.user { border-left: 3px solid #5a9bd4; }
  .entry.result { border-left: 3px solid #6bbf6b; }
  .entry.note { color: #999; font-size: .9em; }
  #examples { margin: 4px 0 12px; color: #999; font-size: .9em; }
  #examples[hidden] { display: none; }
  #examples button { margin: 2px 4px; padding: 3px 10px; border-radius: 999px; font-size: .95em; }
  #voice { display: inline-flex; gap: 8px; align-items: center; padding: 6px 16px; margin: 8px 0; border-radius: 999px;
           background: #1b1b1b; border: 1px solid #444; color: #999; }
  #voice[hidden] { display: none; }
  #voice.active { color: #6bbf6b; border-color: #6bbf6b; animation: listening 1.8s ease-in-out infinite; }
  @keyframes listening { 50% { box-shadow: 0 0 0 6px rgba(107, 191, 107, .18); } }
</style>
</head>
<body>
<main>
<h1>__TITLE__</h1>
<p id="message">Connecting...</p>
<div id="voice" hidden>
  <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2"
       stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18v4"/><path d="M8 22h8"/>
  </svg>
  <span></span>
</div>
<img id="video" alt="" hidden>
<p id="stats"></p>
<div id="controls"></div>
<div id="examples" hidden>Try saying: </div>
<div id="fields"></div>
<div id="log"></div>
</main>
<script>
  const CONFIG = __CONFIG__;
  const video = document.getElementById("video");
  const message = document.getElementById("message");
  const stats = document.getElementById("stats");
  const controlsBox = document.getElementById("controls");
  const fieldsBox = document.getElementById("fields");
  const logBox = document.getElementById("log");
  const voiceBox = document.getElementById("voice");
  const inputs = [];
  let live = !CONFIG.video;
  let pending = false;

  function setPending(on) {
    pending = on;
    inputs.forEach(el => el.disabled = on);
  }

  async function send(id, value) {
    setPending(true);
    message.textContent = "Working...";
    try {
      const response = await fetch("action", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({id, value}),
      });
      const body = await response.json();
      message.textContent = body.error || body.message || "";
      return response.ok;
    } catch (e) {
      message.textContent = "Lost connection to the board.";
      return false;
    } finally {
      setPending(false);
    }
  }

  function addControl(spec) {
    const box = document.createElement("div");
    box.className = "control";
    if (spec.kind !== "button" && spec.label) {
      const label = document.createElement("label");
      label.textContent = spec.label;
      box.appendChild(label);
    }
    if (spec.kind === "button") {
      const button = document.createElement("button");
      button.textContent = spec.label;
      button.onclick = () => send(spec.id, null);
      box.appendChild(button);
      inputs.push(button);
    } else if (spec.kind === "select") {
      const select = document.createElement("select");
      spec.options.forEach(option => select.add(new Option(option, option)));
      if (spec.value) select.value = spec.value;
      select.onchange = () => send(spec.id, select.value);
      box.appendChild(select);
      inputs.push(select);
    } else if (spec.kind === "text") {
      const input = document.createElement("input");
      input.type = "text";
      input.placeholder = spec.placeholder || "";
      input.autocomplete = "off";
      const button = document.createElement("button");
      button.textContent = spec.button || "Send";
      const submit = async () => {
        const value = input.value.trim();
        if (!value || pending) return;
        if (await send(spec.id, value) && spec.clear !== false) input.value = "";
      };
      button.onclick = submit;
      input.onkeydown = e => { if (e.key === "Enter") submit(); };
      box.append(input, button);
      inputs.push(input, button);
    }
    controlsBox.appendChild(box);
  }
  CONFIG.controls.forEach(addControl);

  if (CONFIG.examples) {
    const examplesBox = document.getElementById("examples");
    CONFIG.examples.phrases.forEach(phrase => {
      const button = document.createElement("button");
      button.textContent = phrase;
      button.onclick = () => send(CONFIG.examples.control, phrase);
      examplesBox.appendChild(button);
      inputs.push(button);
    });
    examplesBox.hidden = false;
  }

  function connect() {
    video.hidden = false;
    video.src = "video?t=" + Date.now();
    live = true;
    message.textContent = "";
  }
  if (CONFIG.video) {
    video.onerror = () => {
      live = false;
      video.hidden = true;
      stats.textContent = "";
      message.textContent = "In use by another viewer, or unavailable. Retrying...";
      setTimeout(connect, 3000);
    };
    connect();
  } else {
    message.textContent = "";
  }

  function render(status) {
    voiceBox.hidden = !status.voice;
    if (status.voice) {
      voiceBox.querySelector("span").textContent = status.voice.text;
      voiceBox.classList.toggle("active", status.voice.active);
    }
    fieldsBox.replaceChildren(...status.fields.map(([name, text]) => {
      const box = document.createElement("div");
      box.className = "field";
      const heading = document.createElement("h3");
      heading.textContent = name;
      box.append(heading, text);
      return box;
    }));
    logBox.replaceChildren(...status.log.map(entry => {
      const box = document.createElement("div");
      box.className = "entry " + entry.kind;
      box.textContent = entry.text;
      return box;
    }));
  }

  setInterval(async () => {
    try {
      const status = await (await fetch("status", {cache: "no-store"})).json();
      if (status.error) message.textContent = status.error;
      else if (status.message && !pending) message.textContent = status.message;
      if (live) stats.textContent = Object.entries(status.stats).map(([k, v]) => k + ": " + v).join("   |   ");
      render(status);
    } catch (e) {
      message.textContent = "Lost connection to the board.";
      stats.textContent = "";
    }
  }, 500);
</script>
</body>
</html>
"""


class ActionError(Exception):
    """Raised by ``on_action`` to show the user a message instead of a crash."""


class WebState:
    """What an app publishes to the page. Safe to update from any thread."""

    MAX_LOG = 50

    def __init__(self):
        self._lock = threading.Lock()
        self._stats: dict = {}
        self._error: str | None = None
        self._message = ""
        self._fields: dict[str, str] = {}
        self._log: list[dict] = []
        self._voice: dict | None = None

    def set_stats(self, stats: dict) -> None:
        with self._lock:
            self._stats = stats

    def set_error(self, error: str | None) -> None:
        with self._lock:
            self._error = error

    def set_message(self, message: str) -> None:
        """A status line shown under the title, e.g. "Describing..."."""
        with self._lock:
            self._message = message

    def set_field(self, name: str, text: str) -> None:
        """Show ``text`` under the heading ``name``; an empty text removes the field."""
        with self._lock:
            if text:
                self._fields[name] = text
            else:
                self._fields.pop(name, None)

    def set_voice(self, text: str | None, active: bool = True) -> None:
        """Show a microphone indicator with ``text`` (e.g. "Speak to interact"); None hides it.

        ``active`` means the app is listening now; False dims it while the app is busy.
        """
        with self._lock:
            self._voice = {"text": text, "active": active} if text else None

    def add_log(self, kind: str, text: str) -> None:
        """Add a log entry, newest first. ``kind``: "user", "result" or "note"."""
        with self._lock:
            self._log.insert(0, {"kind": kind, "text": text})
            del self._log[self.MAX_LOG:]

    def reset_stream(self) -> None:
        with self._lock:
            self._stats = {}
            self._error = None

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "stats": self._stats,
                "error": self._error,
                "message": self._message,
                "fields": list(self._fields.items()),
                "log": list(self._log),
                "voice": self._voice,
            }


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


def create_app(
    title: str,
    open_stream: Callable[[], Iterator] | None = None,
    *,
    state: WebState | None = None,
    controls: list[dict] | None = None,
    on_action: Callable[[str, str | None], str | None] | None = None,
    examples: dict | None = None,
    jpeg_quality: int = 80,
) -> Flask:
    """Build the web app.

    ``controls`` are dicts shown on the page, each with ``id`` and ``kind``:
    ``{"kind": "button", "label"}``, ``{"kind": "text", "label", "button",
    "placeholder"}`` or ``{"kind": "select", "label", "options", "value"}``.
    Using one calls ``on_action(id, value)`` (``value`` is None for a button);
    it returns a message to show, or raises ``ActionError``. Only one action
    runs at a time. ``examples`` is ``{"control": id of a text control, "phrases": [...]}``:
    each phrase is shown as a button that sends it to that control.
    """
    app = Flask(__name__)
    viewer = threading.Lock()
    action_lock = threading.Lock()
    state = state or WebState()
    config = json.dumps({"video": open_stream is not None, "controls": controls or [], "examples": examples}).replace("<", "\\u003c")

    def mjpeg(stream):
        import cv2

        try:
            for frame, stats in stream:
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if not ok:
                    continue
                state.set_stats(stats)
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
            state.set_error("The video stream ended.")
        except Exception as exc:
            logger.exception("Video stream failed")
            state.set_error(f"{type(exc).__name__}: {exc}")

    @app.get("/")
    def index():
        return _PAGE.replace("__TITLE__", html.escape(title)).replace("__CONFIG__", config)

    @app.get("/status")
    def get_status():
        return jsonify(state.snapshot())

    if open_stream is not None:
        @app.get("/video")
        def video():
            if not viewer.acquire(blocking=False):
                return Response("In use by another viewer.", status=503)
            state.reset_stream()
            try:
                body = _ViewerBody(open_stream(), mjpeg, viewer)
            except BaseException:
                viewer.release()
                raise
            return Response(body, mimetype="multipart/x-mixed-replace; boundary=frame")

    if on_action is not None:
        known = {control["id"] for control in controls or []}

        @app.post("/action")
        def action():
            data = request.get_json()  # rejects anything but a JSON body, so other sites can't post here
            control_id = data.get("id") if isinstance(data, dict) else None
            value = data.get("value") if isinstance(data, dict) else None
            if control_id not in known or not (value is None or isinstance(value, str)):
                return jsonify(error="Unknown action."), 400
            if not action_lock.acquire(blocking=False):
                return jsonify(error="Busy, try again in a moment."), 409
            try:
                return jsonify(message=on_action(control_id, value) or "")
            except ActionError as exc:
                return jsonify(error=str(exc)), 400
            except Exception as exc:
                logger.exception("Action %s failed", control_id)
                return jsonify(error=f"{type(exc).__name__}: {exc}"), 500
            finally:
                action_lock.release()

    return app


def board_address() -> str | None:
    """The board's own IPv4 address on the network it reaches others through, or None.

    Uses the address of the default route; with no default route (a bare USB
    link), the first address found on any non-loopback interface (Linux only).
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))  # UDP connect sends nothing; it only picks a route
            address = sock.getsockname()[0]
            if address != "0.0.0.0":
                return address
        except OSError:
            pass

        try:
            import fcntl
        except ImportError:
            return None
        for _, name in socket.if_nameindex():
            if name == "lo":
                continue
            try:
                # SIOCGIFADDR: the interface's IPv4 address is at bytes 20-24.
                reply = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
            except OSError:
                continue  # interface has no address
            return socket.inet_ntoa(reply[20:24])
    return None


class _RequestHandler(WSGIRequestHandler):
    timeout = 10  # drop a viewer that vanished (cable pulled) so the next one can connect

    def log_request(self, code="-", size="-"):
        pass  # the status poll would otherwise log every second


def serve(app: Flask, host: str | None = None, port: int = 8080) -> None:
    """Serve ``app`` until Ctrl+C.

    Without ``host``, listen only on localhost, which is what ``adb forward``
    connects to, so the page isn't exposed to the network. ``host="auto"``
    also listens on the board's own address; any other ``host`` is used as given.
    """
    if host == "auto":
        address = board_address()
        if address is None:
            print("Could not find the board's IP address; listening on localhost only. "
                  "Pass --host <board-ip> to choose one.")
        hosts = ["127.0.0.1", *([address] if address else [])]
    elif host:
        hosts = [host]
    else:
        hosts = ["127.0.0.1"]

    servers = [make_server(h, port, app, threaded=True, request_handler=_RequestHandler) for h in hosts]
    for server in servers:
        server.daemon_threads = True
    for h in hosts:
        print(f"Web UI: http://{h}:{port}")
    if "127.0.0.1" in hosts:
        print(f"On your computer, run: adb forward tcp:{port} tcp:{port}\n"
              f"then open http://localhost:{port} in a browser.")
    print("Press Ctrl+C to stop.")
    for server in servers[1:]:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        print("Stopping.")
