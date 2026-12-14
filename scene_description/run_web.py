# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Scene description in a web browser: describe the board's camera view with LiquidAI LFM2-VL-450M.

The page shows the live camera. Press Describe (or type a question and press
Ask) to freeze the picture and have the model on the NPU answer about it.

Usage:
    python3 run_web.py
    python3 run_web.py --camera-device /dev/video0 --rotate 180 --port 8080
"""

import argparse
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from app_utils.demo_utils import DependencyChecker, IncompatibleVersionError, MissingRequirementsError

try:
    DependencyChecker(os.path.join(os.path.dirname(__file__), "requirements.txt")).run()
except (MissingRequirementsError, IncompatibleVersionError) as e:
    print(f"{e}\nRun: python setup_demo.py", file=sys.stderr)
    sys.exit(1)

import cv2

from app_utils.camera import Camera, CameraError, resolve_camera_device, rotate_frame
from app_utils.npu import cleanup_npu_after_inference, setup_npu_for_inference
from app_utils.web import ActionError, WebState, create_app, serve

# The LFM2-VL-450M demo lives under app_utils/torq_examples/LiquidAI/LiquidAI-LFM2-VL-450M/,
# a directory whose name contains hyphens, so it isn't importable as a regular package.
# Add its src/ dir (for the LFM2VL engine) and its own dir (for the model-refresh helper) to
# sys.path directly instead, same as run_gui.py does.
_LFM2VL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..",
    "app_utils", "torq_examples", "LiquidAI", "LiquidAI-LFM2-VL-450M",
)
sys.path.insert(0, os.path.join(_LFM2VL_DIR, "src"))
sys.path.insert(0, _LFM2VL_DIR)

from lfm2vl import LFM2VL
from setup_demo import ensure_lfm2vl_int8_models

DEFAULT_MODELS_DIR = "../models/Synaptics/LiquidAI-LFM2-VL-450M/"
DEFAULT_PROMPT = "Describe this image in two sentences."
VISION_INPUT_SIZE = 256  # the vision encoder takes a static 256x256 image: center-crop, then resize
PREVIEW_FPS = 15
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS = 640, 480, 30  # an explicit size is required: left
                                                        # unconstrained, the ISP camera negotiates
                                                        # 4K and fails to open
HOLD_SECONDS = 10  # keep the captured picture on screen this long after the answer

CONTROLS = [
    {"id": "describe", "kind": "button", "label": "Describe"},
    {"id": "ask", "kind": "text", "label": "Or ask about it", "button": "Ask",
     "placeholder": "What color is the shirt?", "clear": False},
]


def parse_args():
    parser = argparse.ArgumentParser(description="Describe the camera view with LiquidAI LFM2-VL-450M in a web UI.")
    parser.add_argument("--models", default=DEFAULT_MODELS_DIR, help="Directory holding the LFM2-VL-450M assets (default: %(default)s)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt used by the Describe button (default: %(default)s)")
    parser.add_argument("--camera-device", default="auto", help="Camera device, e.g. /dev/video0, or 'auto' to pick the first camera found (default: %(default)s)")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate the camera feed (degrees clockwise, default: %(default)s)")
    parser.add_argument("--no-refresh", action="store_true", help="Skip the model freshness check (offline runs)")
    parser.add_argument("--host", nargs="?", const="auto",
                        help="Also listen on the board's network address, or on HOST if given (default: localhost only)")
    parser.add_argument("--port", type=int, default=8080)
    return parser.parse_args()


def center_crop_square(frame):
    h, w = frame.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    return frame[y0:y0 + side, x0:x0 + side]


class SceneWeb:
    def __init__(self, args, camera, state):
        self.args = args
        self.camera = camera
        self.state = state
        self._vl = None  # loaded on the first request, then reused
        self._vl_lock = threading.Lock()  # the engine runs one inference at a time
        self._frame_lock = threading.Lock()
        self._live_frame = None  # newest camera frame; None while nobody is watching
        self._held_frame = None  # the picture being described, shown instead of the live one
        self._busy = False

    def on_action(self, control_id, value):
        prompt = self.args.prompt if control_id == "describe" else (value or "").strip()
        if not prompt:
            raise ActionError("Type a question.")
        with self._frame_lock:
            if self._busy:
                raise ActionError("Still working on the last picture.")
            if self._live_frame is None:
                raise ActionError("The camera isn't running yet.")
            self._busy = True
            frame = self._held_frame = self._live_frame
        self.state.set_field("Description", "")
        self.state.set_field("Speed", "")
        threading.Thread(target=self._describe, args=(frame, prompt), daemon=True).start()
        return "Looking at the picture..."

    def _describe(self, frame, prompt):
        try:
            resized = cv2.resize(center_crop_square(frame), (VISION_INPUT_SIZE, VISION_INPUT_SIZE),
                                 interpolation=cv2.INTER_AREA)
            with self._vl_lock:
                if self._vl is None:
                    self.state.set_message("Loading the model (first time only)...")
                    self._vl = LFM2VL(str(self.args.models))
                self.state.set_message("Looking at the image...")
                self._vl.encode_image(resized)
                self.state.set_message("Writing the description...")
                text = ""
                for chunk in self._vl.infer_stream(prompt):
                    text += chunk
                    self.state.set_field("Description", text.strip())
                stats = self._vl.stats
            text = text.strip() or "(no description)"
            self.state.set_field("Description", text)
            self.state.set_field("Speed", f"first token {stats['ttft_ms']:.0f} ms, "
                                          f"{stats['n_tokens']} tokens at {stats['tok_per_s']:.1f} tok/s")
            self.state.set_message("")
            self.state.add_log("result", f"{prompt}\n{text}")
        except Exception as exc:
            self.state.set_message(f"Error: {exc}")
        time.sleep(HOLD_SECONDS)
        with self._frame_lock:
            self._held_frame = None
            self._busy = False

    def stream(self):
        """Yield (frame, stats): the live camera, or the picture being described."""
        try:
            with Camera(self.camera, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS) as cam:
                for frame in cam.stream():
                    frame = rotate_frame(frame, self.args.rotate)
                    with self._frame_lock:
                        self._live_frame = frame
                        held = self._held_frame
                    yield (held if held is not None else frame), {"Picture": "captured" if held is not None else "live"}
                    time.sleep(1.0 / PREVIEW_FPS)
        finally:
            with self._frame_lock:
                self._live_frame = None

    def close(self):
        # Release the NPU contexts unless an inference is mid-flight (process exit frees them anyway).
        if self._vl_lock.acquire(blocking=False):
            try:
                if self._vl is not None:
                    self._vl.close()
                    self._vl = None
            finally:
                self._vl_lock.release()


def main():
    args = parse_args()
    try:
        camera = resolve_camera_device(args.camera_device)
    except CameraError as exc:
        sys.exit(f"ERROR: {exc}")
    print(f"Camera: {camera}")

    ensure_lfm2vl_int8_models(args.models, refresh=not args.no_refresh)
    if not (Path(args.models) / "config.json").is_file():
        sys.exit(f"ERROR: LFM2-VL-450M model set not found in {args.models}. Run: python setup_demo.py")

    setup_npu_for_inference()
    scene = SceneWeb(args, camera, WebState())
    try:
        app = create_app("Scene Description", scene.stream, state=scene.state, controls=CONTROLS,
                         on_action=scene.on_action)
        serve(app, args.host, args.port)
    finally:
        scene.close()
        cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
