#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""MobileNetV2 image classification of an image file, viewed in a web browser.

The page only displays the result: the image with the top guess on it, and the
top five guesses with their scores underneath.

Usage:
    python3 run_web.py --image ../samples/dog_bike_car.jpg
    python3 run_web.py --image photo.jpg --port 8080
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app_utils.demo_utils import DependencyChecker, IncompatibleVersionError, MissingRequirementsError

try:
    DependencyChecker(
        os.path.join(os.path.dirname(__file__), "requirements.txt"),
        version_map={"torq.runtime": ">=2.3.0"},
    ).run()
except (MissingRequirementsError, IncompatibleVersionError) as e:
    print(f"{e}\nRun: python setup_demo.py", file=sys.stderr)
    sys.exit(1)

import cv2
import numpy as np
from PIL import Image

from app_utils.npu import cleanup_npu_after_inference, setup_npu_for_inference
from app_utils.torq_examples.utils.inference import SimpleVMFBInferenceRunner
from app_utils.web import create_app, serve

INPUT_SIZE = 224
# Output quantization of the int8 MobileNetV2 model (same as run_cli.py).
OUTPUT_SCALE = 256.0
OUTPUT_BIAS = -128
TOP_K = 5


def parse_args():
    parser = argparse.ArgumentParser(description="MobileNetV2 image classification with a web UI.")
    parser.add_argument("--model", default="../models/Synaptics/mobilenet_v2-int8-torq/MobileNetv2_int8.vmfb")
    parser.add_argument("--labels", default="../models/Synaptics/mobilenet_v2-int8-torq/labels.json")
    parser.add_argument("--device", default="torq")
    parser.add_argument("--image", required=True, help="Path to the image file to classify")
    parser.add_argument("--host", nargs="?", const="auto",
                        help="Also listen on the board's network address, or on HOST if given (default: localhost only)")
    parser.add_argument("--port", type=int, default=8080)
    return parser.parse_args()


def load_labels(path):
    """Return {class index: name} from a labels JSON ({"labels": [...]} or {"labels": {"0": ...}})."""
    with open(path) as f:
        labels = json.load(f)["labels"]
    if isinstance(labels, list):
        return dict(enumerate(labels))
    return {int(k): v for k, v in labels.items()}


def classify(runner, pil_image, labels):
    """Return the TOP_K (name, score) guesses for a PIL image, best first.

    Preprocessing is the same as run_cli.py (Pillow's default resize to 224x224),
    so both apps give the same answer for the same picture.
    """
    rgb = np.array(pil_image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE)), dtype=np.uint8)
    input_data = (rgb.astype(np.float32) - 127).astype(np.int8)[np.newaxis]
    raw = runner.infer(input_data)
    scores = ((raw.astype(np.float32) - OUTPUT_BIAS) / OUTPUT_SCALE).flatten()
    best = np.argsort(scores)[::-1][:TOP_K]
    return [(labels.get(int(i), f"Class {i}"), float(scores[i])) for i in best]


def draw_top_guess(frame, guesses):
    """Draw the best guess (first name only) on a black label at the top left of ``frame``."""
    text = guesses[0][0].split(",")[0]
    scale = max(0.6, frame.shape[1] / 640)
    thickness = max(1, round(scale * 2))
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(frame, (8, 8), (24 + width, 24 + height + baseline), (0, 0, 0), -1)
    cv2.putText(frame, text, (16, 16 + height), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


def stats_for(guesses, runner):
    stats = {"NPU": f"{runner.infer_time_ms:.1f} ms"}
    for rank, (name, score) in enumerate(guesses, 1):
        stats[f"#{rank}"] = f"{name.split(',')[0]} ({score:.2f})"
    return stats


def classify_stream(args, runner, labels):
    """Classify --image once, then yield (annotated image, stats) for as long as the page is open."""
    try:
        pil_image = Image.open(args.image)
        pil_image.load()
    except Exception as e:
        raise FileNotFoundError(f"could not read image {args.image}: {e}") from e
    guesses = classify(runner, pil_image, labels)
    image = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    annotated = draw_top_guess(image, guesses)
    stats = stats_for(guesses, runner)
    while True:  # the picture never changes; send it again to keep the stream open
        yield annotated, stats
        time.sleep(0.5)


def main():
    args = parse_args()
    for path in (args.model, args.labels, args.image):
        if not os.path.exists(path):
            sys.exit(f"File not found: {path}. For the model files, run: python setup_demo.py")
    setup_npu_for_inference()
    try:
        runner = SimpleVMFBInferenceRunner(
            args.model, device_uri=args.device, function="main", load_model_to_mem=True,
            device_io=True,  # the default dmabuf allocator needs device-backed I/O
        )
        labels = load_labels(args.labels)
        app = create_app("Image Classification", lambda: classify_stream(args, runner, labels))
        serve(app, args.host, args.port)
    finally:
        cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
