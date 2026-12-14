#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""YOLOv8 object detection on the board's camera, viewed in a web browser.

Usage:
    python3 run_web.py
    python3 run_web.py --camera-device /dev/video0 --port 8080
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app_utils.demo_utils import DependencyChecker, IncompatibleVersionError, MissingRequirementsError

try:
    DependencyChecker(
        os.path.join(os.path.dirname(__file__), "..", "requirements.txt"),
        version_map={"torq.runtime": ">=2.3.0"},
    ).run()
except (MissingRequirementsError, IncompatibleVersionError) as e:
    print(f"{e}\nRun: ./setup_demos.sh", file=sys.stderr)
    sys.exit(1)

import results
import vision
from app_utils.camera import Camera, rotate_frame
from app_utils.npu import cleanup_npu_after_inference, setup_npu_for_inference
from app_utils.torq_examples.utils.inference import SimpleVMFBInferenceRunner
from app_utils.web import create_app, serve


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 object detection with a web UI.")
    parser.add_argument("--model", default="../models/Synaptics/yolov8-od-nano-320-int8-torq/yolo_od.vmfb")
    parser.add_argument("--labels", default="labels.json")
    parser.add_argument("--device", default="torq")
    parser.add_argument("--camera-device", default="auto", help="Camera device, e.g. /dev/video0 (default: %(default)s)")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                        help="Rotate camera feed (degrees clockwise, default: %(default)s)")
    parser.add_argument("--flip", action="store_true", help="Flip video frames vertically")
    parser.add_argument("--host", nargs="?", const="auto",
                        help="Also listen on the board's network address, or on HOST if given (default: localhost only)")
    parser.add_argument("--port", type=int, default=8080)
    return parser.parse_args()


def detect_stream(args, runner, labels):
    """Yield (annotated frame, stats) from the board's camera until closed."""
    import cv2

    with Camera(args.camera_device, width=args.camera_width, height=args.camera_height,
                fps=args.camera_fps) as camera:
        last = time.monotonic()
        fps = 0.0
        for frame in camera.stream():
            frame = rotate_frame(frame, args.rotate)
            if args.flip:
                frame = cv2.flip(frame, 0)

            input_data, pad_info, orig_shape = vision.preprocess_frame(frame)
            outputs = vision.dequantize_out(runner.infer(input_data))
            detections = vision.postprocess(outputs, orig_shape, pad_info, labels)

            # The camera stream can repeat a frame; don't run faster than it.
            time.sleep(max(0.0, 1.0 / args.camera_fps - (time.monotonic() - last)))
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / (now - last) if fps else 1.0 / (now - last)
            last = now

            yield vision.draw_detections(frame, detections), {
                "FPS": f"{fps:.1f}",
                "NPU": f"{runner.infer_time_ms:.1f} ms",
                "Objects": ", ".join(results.detection_to_record(*d)["label"] for d in detections) or "none",
            }


def main():
    args = parse_args()
    setup_npu_for_inference()
    try:
        runner = SimpleVMFBInferenceRunner(
            args.model, device_uri=args.device, function="main", load_model_to_mem=True,
            device_io=True,  # the default dmabuf allocator needs device-backed I/O
        )
        labels = results.load_labels(args.labels)
        app = create_app("Object Detection", lambda: detect_stream(args, runner, labels))
        serve(app, args.host, args.port)
    finally:
        cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
