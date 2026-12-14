# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Face detection and recognition on the board's camera, viewed in a web browser.

The page shows the camera with detected faces and the names of recognized
people. Type a name and press Enroll to register the face in view; remove
people the same way.

Usage:
    python3 run_web.py
    python3 run_web.py --camera-device /dev/video0 --rotate 180 --port 8080

Accepts the same model and camera options as run_gui.py, plus --host/--port.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from app_utils.camera import Camera, rotate_frame
from app_utils.log import configure_logging
from app_utils.npu import cleanup_npu_after_inference
from app_utils.torq_examples.utils.npu import configure_npu_userspace_frequency
from app_utils.torq_examples.utils.runtime import build_runtime_flags
from app_utils.web import ActionError, WebState, create_app, serve
from face_id.src import infer
from face_id.src.recognition import FaceDatabase

logger = logging.getLogger(__name__)

MAX_NAME_LENGTH = 64
ENROLL_TIMEOUT_SECONDS = 30
ACTION_TIMEOUT_SECONDS = 5

CONTROLS = [
    {"id": "enroll", "kind": "text", "label": "Enroll the face in view", "button": "Enroll",
     "placeholder": "Name"},
    {"id": "remove", "kind": "text", "label": "Remove a person", "button": "Remove",
     "placeholder": "Name"},
    {"id": "remove_all", "kind": "button", "label": "Remove everyone"},
]


def parse_web_args():
    """Split this script's options from the ones face_id.src.infer understands."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", nargs="?", const="auto",
                        help="Also listen on the board's network address, or on HOST if given (default: localhost only)")
    parser.add_argument("--port", type=int, default=8080)
    web_args, rest = parser.parse_known_args()
    if any(flag in rest for flag in ("-h", "--help")):
        print("Web options (all other options are shared with run_gui.py):\n"
              "  --host [HOST] Also listen on the board's network address, or on HOST (default: localhost only)\n"
              "  --port PORT   Port to listen on (default: 8080)\n")
    args = infer.parse_args(rest)
    if args.image or args.enroll or args.remove or args.remove_all:
        raise SystemExit("--image, --enroll, --remove and --remove-all are only supported by run_cli.py; "
                         "use the page's controls instead")
    return web_args, args


class _Enrollment:
    def __init__(self, name, frames_needed):
        self.name = name
        self.frames_needed = frames_needed
        self.vectors = []
        self.deadline = time.monotonic() + ENROLL_TIMEOUT_SECONDS


class FaceWeb:
    """Runs the recognition pipeline on the camera and handles enrollment from the page.

    The face database is only changed by the camera thread, between frames, because
    recognition reads it while a frame is processed.
    """

    def __init__(self, args, process_fn, latest_embeddings, database, state):
        self.args = args
        self.process_fn = process_fn
        self.latest_embeddings = latest_embeddings
        self.database = database
        self.state = state
        self._lock = threading.Lock()
        self._streaming = False
        self._tasks = []  # (function, done event, result holder) waiting for the camera thread
        self._enrollment = None
        self._publish_enrolled()

    def _publish_enrolled(self):
        names = sorted(self.database.embeddings)
        self.state.set_field("Enrolled", ", ".join(names) or "(nobody yet)")

    # ---- page actions (request threads) ----

    def on_action(self, control_id, value):
        if control_id == "remove_all":
            return self._call(self._remove, sorted(self.database.embeddings))
        name = (value or "").strip()
        if not name:
            raise ActionError("Enter a name.")
        if len(name) > MAX_NAME_LENGTH:
            raise ActionError(f"Names can be at most {MAX_NAME_LENGTH} characters.")
        if control_id == "remove":
            return self._call(self._remove, [name])
        return self._call(self._start_enrollment, name)

    def _call(self, function, *args):
        """Run ``function`` on the camera thread (or here if the camera isn't running)."""
        with self._lock:
            if not self._streaming:
                return function(*args)
            done, result = threading.Event(), {}
            self._tasks.append((lambda: function(*args), done, result))
        if not done.wait(ACTION_TIMEOUT_SECONDS):
            raise ActionError("The camera isn't responding.")
        if "error" in result:
            raise result["error"]
        return result["value"]

    # ---- camera thread ----

    def _remove(self, names):
        missing = [name for name in names if name not in self.database.embeddings]
        if missing:
            enrolled = ", ".join(sorted(self.database.embeddings)) or "nobody"
            raise ActionError(f"Not enrolled: {', '.join(missing)}. Enrolled: {enrolled}.")
        if not names:
            return "Nobody is enrolled."
        for name in names:
            self.database.remove(name)
        self._publish_enrolled()
        message = f"Removed {', '.join(names)}."
        self.state.add_log("note", message)
        return message

    def _start_enrollment(self, name):
        if self._enrollment is not None:
            raise ActionError(f"Still enrolling {self._enrollment.name}.")
        if not self._streaming:
            raise ActionError("The camera isn't running.")
        self._enrollment = _Enrollment(name, self.args.enroll_frames)
        return f"Enrolling {name}: look at the camera."

    def _step_enrollment(self, annotated):
        job = self._enrollment
        if job is None:
            return
        if len(self.latest_embeddings) == 1:
            job.vectors.append(np.asarray(self.latest_embeddings[0], dtype=np.float32).reshape(-1))
            self.state.set_message(f"Enrolling {job.name}: {len(job.vectors)}/{job.frames_needed}")
        elif self.latest_embeddings:
            self.state.set_message("Enrolling: only one face should be in view.")
        else:
            self.state.set_message(f"Enrolling {job.name}: no face found.")
        cv2.putText(annotated, f"Enrolling {job.name} {len(job.vectors)}/{job.frames_needed}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        if len(job.vectors) >= job.frames_needed:
            self._enrollment = None
            self._finish_enrollment(job)
        elif time.monotonic() > job.deadline:
            self._enrollment = None
            self._report(f"Could not enroll {job.name}: saw a single face in only {len(job.vectors)} of "
                         f"{job.frames_needed} frames within {ENROLL_TIMEOUT_SECONDS} s. Nothing saved.")

    def _finish_enrollment(self, job):
        matched, score = self.database.match(np.mean(job.vectors, axis=0))
        if matched is not None and matched != job.name and score >= self.args.match_threshold:
            self._report(f"This face is already enrolled as {matched} (similarity {score:.2f}). Nothing saved.")
            return
        updated = job.name in self.database.embeddings
        self.database.enroll_many(job.name, job.vectors)
        self._publish_enrolled()
        self._report(f"{'Updated' if updated else 'Enrolled'} {job.name}.")

    def _report(self, message):
        self.state.set_message(message)
        self.state.add_log("result", message)

    def _drain_tasks(self):
        with self._lock:
            tasks, self._tasks = self._tasks, []
        for function, done, result in tasks:
            try:
                result["value"] = function()
            except Exception as exc:
                result["error"] = exc
            done.set()

    def stream(self):
        """Yield (annotated frame, stats) from the camera until closed."""
        args = self.args
        with self._lock:
            self._streaming = True
        try:
            with Camera(args.camera_device, width=args.camera_width, height=args.camera_height,
                        fps=args.camera_fps) as camera:
                last = time.monotonic()
                fps = 0.0
                for frame in camera.stream():
                    self._drain_tasks()
                    self.latest_embeddings.clear()
                    annotated, _detections, infer_ms, status = self.process_fn(rotate_frame(frame, args.rotate))
                    self._step_enrollment(annotated)

                    now = time.monotonic()
                    fps = 0.9 * fps + 0.1 / (now - last) if fps else 1.0 / (now - last)
                    last = now
                    yield annotated, {"FPS": f"{fps:.1f}", "NPU": f"{infer_ms:.1f} ms", "Now": status}
        finally:
            with self._lock:
                self._streaming = False
            self._enrollment = None  # nobody is watching any more
            self._drain_tasks()  # don't leave a waiting request hanging


def main():
    web_args, args = parse_web_args()
    configure_logging(args.logging, args.log_file)
    infer.ensure_face_models()
    runtime_flags = build_runtime_flags(args.tda, args.runtime_flags)
    ok, message = configure_npu_userspace_frequency("max")
    logger.info("[NPU] %s", message)

    runner, keypoint_runner, embedding_runner = infer.load_runners(args, runtime_flags)
    try:
        database = FaceDatabase(args.face_database)
        latest_embeddings = []
        process_fn = infer.make_process_fn(
            runner, args, keypoint_runner, embedding_runner, database,
            embedding_sink=latest_embeddings.extend,
        )
        state = WebState()
        state.set_field("Note", "For personalization only. Not biometric grade: do not use it to "
                                "identify or authenticate anyone.")
        face_web = FaceWeb(args, process_fn, latest_embeddings, database, state)
        app = create_app("Face ID", face_web.stream, state=state, controls=CONTROLS,
                         on_action=face_web.on_action)
        serve(app, web_args.host, web_args.port)
    finally:
        cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
