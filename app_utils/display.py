# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Show a saved JPEG on the board's Wayland display via GStreamer."""

from __future__ import annotations

import os
import re
import shutil
import socket
import struct
import subprocess
import time
from pathlib import Path

from PIL import Image

WESTON_INI = Path("/etc/xdg/weston/weston.ini")


# Where a Wayland compositor's socket can be, after any value already in WAYLAND_DISPLAY.
# Login shells on the board export /run/wayland-0 (weston-socket.sh), but Weston here serves
# wayland-1 in XDG_RUNTIME_DIR; a client that connects to a socket nobody answers waits forever.
_GLOBAL_WAYLAND_SOCKET = "/run/wayland-0"
_PROBE_TIMEOUT_SECONDS = 1.0


def _wayland_socket_answers(path: str, timeout: float = _PROBE_TIMEOUT_SECONDS) -> bool:
    """True if a Wayland compositor is listening on ``path`` and replies.

    Connecting is not enough (a socket can accept connections and never answer), so this
    sends one ``wl_display.sync`` request and waits for the reply.
    """
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(path)
            # Object 1 (wl_display), opcode 0 (sync), size 12 bytes, new object id 2.
            sock.sendall(struct.pack("=III", 1, (12 << 16) | 0, 2))
            return len(sock.recv(12)) > 0
    except OSError:  # missing, refused, permission denied, or no answer in time
        return False


def _find_wayland_socket(runtime_dir: str) -> str | None:
    """The first of WAYLAND_DISPLAY (if set), wayland-1, wayland-0, /run/wayland-0 that answers."""
    candidates = []
    inherited = os.environ.get("WAYLAND_DISPLAY")
    if inherited:
        candidates.append(inherited)
    candidates += ["wayland-1", "wayland-0", _GLOBAL_WAYLAND_SOCKET]

    for name in dict.fromkeys(candidates):  # drop duplicates, keep order
        path = name if os.path.isabs(name) else os.path.join(runtime_dir, name)
        if os.path.exists(path) and _wayland_socket_answers(path):
            return name
    return None


def enable_wayland_display(*, qt: bool = False) -> None:
    """Set the env vars needed to draw on the board's display. Call once before showing anything.

    ``WAYLAND_DISPLAY`` is kept if it points at a compositor that answers; otherwise the
    first working socket is used (see ``_find_wayland_socket``). ``qt=True`` also selects
    Qt's Wayland backend, so call it before creating the ``QApplication``.
    """
    runtime_dir = os.environ.setdefault("XDG_RUNTIME_DIR", "/var/run/user/0")
    inherited = os.environ.get("WAYLAND_DISPLAY")
    found = _find_wayland_socket(runtime_dir)
    if found is None:
        # Weston isn't answering anywhere; keep what was set so the app reports its own error.
        os.environ.setdefault("WAYLAND_DISPLAY", "wayland-1")
        print(f"Warning: no Wayland compositor answered in {runtime_dir} or at {_GLOBAL_WAYLAND_SOCKET}; "
              "is weston running? (systemctl status weston)")
    else:
        if inherited and inherited != found:
            print(f"WAYLAND_DISPLAY={inherited} does not answer; using {found} instead.")
        os.environ["WAYLAND_DISPLAY"] = found
    os.environ.setdefault("WESTON_DISABLE_GBM_MODIFIERS", "true")
    if qt:
        os.environ["QT_QPA_PLATFORM"] = "wayland"


def _weston_orientation() -> str | None:
    """"portrait" if weston.ini rotates the screen by a quarter turn, else None."""
    try:
        text = WESTON_INI.read_text()
    except OSError:
        return None
    rotated = re.search(r"^\s*transform\s*=\s*(flipped-)?(rotate-)?(90|270)\b", text, re.MULTILINE)
    return "portrait" if rotated else None


def display_resolution() -> tuple[int, int]:
    """(width, height) of the display, from the first of these that says:

    ``DISPLAY_WIDTH``/``DISPLAY_HEIGHT``, ``ORIENTATION``, the screen rotation in
    weston.ini (which systemd services see, unlike /etc/profile), else landscape.
    """
    orientation = os.environ.get("ORIENTATION", "").lower() or _weston_orientation()
    width, height = (480, 800) if orientation == "portrait" else (800, 480)
    return (
        int(os.environ.get("DISPLAY_WIDTH") or width),
        int(os.environ.get("DISPLAY_HEIGHT") or height),
    )


# Height of the Synaptics desktop shell's panel. Weston gives a maximized window the screen
# minus this (800x480 -> 800x450 on the board).
DESKTOP_PANEL_SIZE = 30


def _desktop_panel_edge() -> str | None:
    """"top"/"bottom"/"left"/"right" if weston.ini enables the desktop shell's panel, else None.

    ``portrait_setup.sh`` turns the shell off (``#shell=``, ``panel-position=none``), which
    leaves nothing covering the screen.
    """
    try:
        text = WESTON_INI.read_text()
    except OSError:
        return None
    if not re.search(r"^\s*shell\s*=", text, re.MULTILINE):  # commented out or missing: no desktop shell
        return None
    match = re.search(r"^\s*panel-position\s*=\s*(\w+)", text, re.MULTILINE)
    edge = match.group(1).lower() if match else "top"  # weston's default
    return edge if edge in ("top", "bottom", "left", "right") else None


def usable_area() -> tuple[int, int, int, int]:
    """(x, y, width, height) of the screen not covered by the desktop shell's panel.

    Use this instead of ``display_resolution()`` for a window that must stay fully visible.
    Equal to the whole display when there is no panel (see ``_desktop_panel_edge``).
    """
    width, height = display_resolution()
    edge = _desktop_panel_edge()
    if edge == "top":
        return 0, DESKTOP_PANEL_SIZE, width, height - DESKTOP_PANEL_SIZE
    if edge == "bottom":
        return 0, 0, width, height - DESKTOP_PANEL_SIZE
    if edge == "left":
        return DESKTOP_PANEL_SIZE, 0, width - DESKTOP_PANEL_SIZE, height
    if edge == "right":
        return 0, 0, width - DESKTOP_PANEL_SIZE, height
    return 0, 0, width, height


def is_portrait() -> bool:
    width, height = display_resolution()
    return height > width


def fit_to_display(img: Image.Image, width: int | None = None, height: int | None = None,
                    fill: tuple[int, int, int] = (0, 0, 0)):
    """Letterbox ``img`` onto a ``width``x``height`` canvas (default: ``display_resolution()``).

    Preserves aspect ratio, centering the resized image on a ``fill``-colored
    canvas - this holds in portrait mode too, where the display is narrower
    than most source images. Returns ``(canvas, scale, dx, dy)``; ``scale``/
    ``dx``/``dy`` let callers remap coordinates (e.g. detection boxes) from
    the original image onto the canvas.
    """
    box_w, box_h = (width, height) if width and height else display_resolution()
    if img.mode != "RGB":
        img = img.convert("RGB")

    w, h = img.size
    scale = min(box_w / w, box_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = img.resize((new_w, new_h), Image.BILINEAR) if (new_w, new_h) != (w, h) else img

    canvas = Image.new("RGB", (box_w, box_h), fill)
    dx, dy = (box_w - new_w) // 2, (box_h - new_h) // 2
    canvas.paste(resized, (dx, dy))
    return canvas, scale, dx, dy


def show_image(image_path, seconds: float = 5, width: int | None = None, height: int | None = None) -> None:
    """Show a JPEG on the Wayland display for ``seconds`` via gst-launch-1.0, then close it.

    Assumes ``image_path`` is already sized to fit the display (see
    ``fit_to_display``); it is not itself aspect-ratio aware.
    """
    if not shutil.which("gst-launch-1.0"):
        print("gst-launch-1.0 not found; cannot display image.")
        return

    disp_w, disp_h = (width, height) if width and height else display_resolution()
    print(f"Displaying {image_path} at {disp_w}x{disp_h} for {seconds}s...")

    cmd = [
        "gst-launch-1.0",
        "filesrc", f"location={image_path}", "!",
        "jpegdec", "!",
        "videoconvert", "!",
        "imagefreeze", "!",
        "videoscale", "!",
        f"video/x-raw,width={disp_w},height={disp_h}", "!",
        "waylandsink",
    ]
    try:
        proc = subprocess.Popen(cmd)
    except Exception as exc:
        print(f"Failed to launch gst-launch-1.0: {exc}")
        return

    try:
        time.sleep(seconds)
    except KeyboardInterrupt:
        pass
    proc.terminate()
    proc.wait()
    print("Display closed.")


class LiveDisplay:
    """Push a live stream of BGR frames to the Wayland display via GStreamer ``appsrc``.

    Unlike ``show_image()`` (which relaunches ``gst-launch-1.0`` per still), this
    keeps one pipeline open so frames stream continuously - use it for a camera
    preview. Pushing the same frame once and pausing (rather than pushing again)
    holds it on screen, since the sink just keeps displaying the last buffer it
    received. Requires PyGObject (``gi.repository.Gst``).
    """

    def __init__(self, width: int, height: int, fps: int = 15, sink_name: str = "waylandsink"):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self._Gst = Gst
        self._fps = fps
        self._frame_index = 0

        pipeline_str = (
            "appsrc name=src format=time is-live=true block=true ! "
            f"video/x-raw,format=BGRA,width={width},height={height},framerate={fps}/1 ! "
            f"{sink_name} sync=false"
        )
        self._pipeline = Gst.parse_launch(pipeline_str)
        self._appsrc = self._pipeline.get_by_name("src")
        self._pipeline.set_state(Gst.State.PLAYING)

    def push(self, bgr_frame) -> None:
        """Push one BGR frame, already sized to the pipeline's width/height."""
        import cv2

        Gst = self._Gst
        data = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2BGRA).tobytes()
        buf = Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        if self._fps > 0:
            duration = Gst.SECOND // self._fps
            buf.pts = self._frame_index * duration
            buf.duration = duration
        self._frame_index += 1

        ret = self._appsrc.emit("push-buffer", buf)
        if ret != Gst.FlowReturn.OK:
            print(f"Warning: failed to display frame: {ret}")

    def close(self) -> None:
        Gst = self._Gst
        try:
            self._appsrc.emit("end-of-stream")
        except Exception:
            pass

        bus = self._pipeline.get_bus()
        if bus is not None:
            bus.timed_pop_filtered(Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        self._pipeline.set_state(Gst.State.READY)
        self._pipeline.get_state(Gst.SECOND)
        self._pipeline.set_state(Gst.State.NULL)
        self._pipeline.get_state(Gst.SECOND)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
