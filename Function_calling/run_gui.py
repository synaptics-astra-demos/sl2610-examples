"""PyQt6 launcher for the FunctionGemma physical-AI demo.

By default the WLED Neopixel ring is OFF. Pass ``--wled-port /dev/ttyACM0``
to drive an Adafruit Mini Sparkle Motion over USB-CDC.

Run:
    python3 run_gui.py --wled-port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
import locale
from pathlib import Path

# Make the shared utils/ package importable from Function_calling/.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app_utils.demo_utils import DependencyChecker, IncompatibleVersionError, MissingRequirementsError
from app_utils.display import enable_wayland_display

try:
    DependencyChecker(
        os.path.join(os.path.dirname(__file__), "requirements.txt"),
        version_map={"torq.runtime": ">=2.3.0"},
    ).run()
except (MissingRequirementsError, IncompatibleVersionError) as e:
    print(f"{e}\nRun: python setup_demo.py", file=sys.stderr)
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# Must be set before importing PyQt6
os.environ["LC_ALL"] = "C.UTF-8"
os.environ["LANG"] = "C.UTF-8"

# Set the C-level locale explicitly
locale.setlocale(locale.LC_ALL, "en_US.utf8")

from PyQt6.QtWidgets import QApplication

from chat_window import AlarmSignals, ChatWindow
from cpu_governor import ensure_performance_governor
from dispatcher import Dispatcher
from hardware import HardwareDevice
from llamacpp import FunctionGemmaModel
from theme import apply_theme
from voice import make_voice_pipeline
from wled import WLEDSerialClient


DEFAULT_MODEL = (
    Path(__file__).resolve().parent
    / "../models" / "functiongemma-physical-ai-v10-Q5_K_M.gguf"
)


def main() -> int:
    ensure_performance_governor()
    p = argparse.ArgumentParser(
        description="FunctionGemma physical-AI PyQt demo on SL2619",
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                   help=f"Path to the GGUF model. Default: {DEFAULT_MODEL}")
    p.add_argument(
        "--wled-port",
        help="USB-CDC port for the Mini Sparkle Motion. If omitted, the "
             "first /dev/ttyACM* is auto-detected.",
    )
    p.add_argument(
        "--no-wled",
        action="store_true",
        help="Disable WLED entirely, even if a /dev/ttyACM* is present.",
    )
    p.add_argument("--wled-baud", type=int, default=115200,
                   help="WLED serial baud rate (default 115200)")
    p.add_argument("--fullscreen", action="store_true",
                   help="Open the window full-screen (recommended on the 7\" panel)")
    p.add_argument(
        "--voice",
        choices=("off", "stub", "moonshine"),
        default="off",
        help="Voice input mode (default off). 'stub' uses canned phrases; "
             "'moonshine' uses the Torq-accelerated Moonshine ASR.",
    )
    p.add_argument(
        "--mic", "--audio-device",
        dest="mic",
        help="Sounddevice selector (numeric index or name substring) for "
             "the input device. Default: a USB microphone, then the PDM "
             "microphones.",
    )
    p.add_argument(
        "--moonshine-dir",
        type=Path,
        help="Directory holding Moonshine VMFB artifacts. Defaults to "
             "<repo>/models/Synaptics/moonshine-tiny-bf16-torq/ when "
             "--voice=moonshine.",
    )
    p.add_argument(
        "--screenshot-dir",
        type=Path,
        default=Path("/tmp"),
        help="Directory for Ctrl+P screenshots (default /tmp).",
    )
    args = p.parse_args()

    enable_wayland_display(qt=True)
    app = QApplication(sys.argv)
    apply_theme(app)

    print(f"Loading model from {args.model}")
    model = FunctionGemmaModel(str(args.model))

    # WLED auto-detect: --no-wled overrides everything; --wled-port pins a
    # specific device; otherwise probe /dev/ttyACM* and use the first match.
    wled: WLEDSerialClient | None = None
    if not args.no_wled:
        wled_port = args.wled_port
        if not wled_port:
            candidates = sorted(glob.glob("/dev/ttyACM*"))
            if candidates:
                wled_port = candidates[0]
                logging.info("auto-detected WLED port: %s", wled_port)
        if wled_port:
            try:
                wled = WLEDSerialClient(port=wled_port, baud=args.wled_baud)
            except Exception:  # noqa: BLE001
                logging.exception(
                    "WLED client failed to open %s — falling back to HAT-only",
                    wled_port,
                )
                wled = None
        else:
            logging.info("no WLED device detected — running in HAT-only mode")
    alarm_signals = AlarmSignals()
    hardware = HardwareDevice(wled=wled, on_async_event=alarm_signals.fired.emit)
    dispatcher = Dispatcher(hardware)

    voice = None
    if args.voice != "off":
        voice = make_voice_pipeline(
            on_text=lambda _t: None,
            mode=args.voice,
            mic_device=args.mic,
            moonshine_dir=args.moonshine_dir,
        )

    win = ChatWindow(
        model=model,
        dispatcher=dispatcher,
        voice=voice,
        screenshot_dir=args.screenshot_dir,
        alarm_signals=alarm_signals,
    )
    if args.fullscreen:
        win.showFullScreen()
    else:
        # Maximized, the compositor sizes the window to what the desktop shell's panel leaves
        # free. A plain show() used the whole display plus the window frame, which ran past the edge.
        win.showMaximized()
    try:
        return app.exec()
    finally:
        if voice is not None:
            voice.stop()
        dispatcher.cleanup()
        hardware.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
