"""FunctionGemma physical-AI demo in a web browser.

Type a command on the page ("turn the lights red", "set an alarm for 5 minutes")
and the model turns it into tool calls that run on the board's hardware: LEDs,
buzzer, alarms, and the optional WLED ring. Each turn and its results are listed
on the page.

    python3 run_web.py
    python3 run_web.py --voice moonshine --port 8080

The page can drive the board's hardware, and it has no password: anyone who can
reach the address it prints can use it.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
import threading
from pathlib import Path

# Make the shared utils/ package importable from Function_calling/.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app_utils.demo_utils import DependencyChecker, IncompatibleVersionError, MissingRequirementsError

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

from app_utils.web import ActionError, WebState, create_app, serve
from cpu_governor import ensure_performance_governor
from dispatcher import Dispatcher
from hardware import HardwareDevice
from llamacpp import FunctionGemmaModel
from voice import VoicePipeline, make_voice_pipeline
from wled import WLEDSerialClient

DEFAULT_MODEL = (
    Path(__file__).resolve().parent
    / "../models" / "functiongemma-physical-ai-v10-Q5_K_M.gguf"
)
MAX_PROMPT_LENGTH = 500
SPEAK_PROMPT = "Speak to interact"

# Verbatim prompts from the README's "Try saying..." list, one each for lights, buzzer and status.
EXAMPLES = {"control": "prompt",
            "phrases": ["Turn the red light on", "Make a beep", "How much memory is free?"]}

CONTROLS = [
    {"id": "prompt", "kind": "text", "label": "Command", "button": "Send",
     "placeholder": "Turn the lights red"},
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FunctionGemma physical-AI demo on SL2619 with a web UI")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                   help=f"Path to the GGUF model. Default: {DEFAULT_MODEL}")
    p.add_argument("--wled-port",
                   help="USB-CDC port for the Mini Sparkle Motion (e.g. /dev/ttyACM0). "
                        "If omitted, the first /dev/ttyACM* is auto-detected.")
    p.add_argument("--no-wled", action="store_true",
                   help="Disable WLED entirely, even if a /dev/ttyACM* is present.")
    p.add_argument("--wled-baud", type=int, default=115200, help="WLED serial baud rate (default 115200)")
    p.add_argument("--voice", choices=("off", "stub", "moonshine"), default="off",
                   help="Also take commands from the board's microphone (default off). 'stub' uses "
                        "canned phrases; 'moonshine' uses the Torq-accelerated Moonshine ASR.")
    p.add_argument("--mic", help="Sounddevice selector (numeric index or name substring) for the "
                                 "input device. Defaults to the system default input.")
    p.add_argument("--moonshine-dir", type=Path,
                   help="Directory holding Moonshine VMFB artifacts. Defaults to "
                        "<repo>/models/Synaptics/moonshine-tiny-bf16-torq/ when --voice=moonshine.")
    p.add_argument("--host", nargs="?", const="auto",
                   help="Also listen on the board's network address, or on HOST if given (default: localhost only)")
    p.add_argument("--port", type=int, default=8080)
    return p.parse_args()


def open_wled(args) -> WLEDSerialClient | None:
    """The WLED ring, from --wled-port or the first /dev/ttyACM*; None if absent or disabled."""
    if args.no_wled:
        return None
    wled_port = args.wled_port
    if not wled_port:
        candidates = sorted(glob.glob("/dev/ttyACM*"))
        if not candidates:
            logging.info("no WLED device detected — running in HAT-only mode")
            return None
        wled_port = candidates[0]
        logging.info("auto-detected WLED port: %s", wled_port)
    try:
        return WLEDSerialClient(port=wled_port, baud=args.wled_baud)
    except Exception:  # noqa: BLE001
        logging.exception("WLED client failed to open %s — falling back to HAT-only", wled_port)
        return None


class FunctionCallingWeb:
    def __init__(self, model: FunctionGemmaModel, dispatcher: Dispatcher, state: WebState):
        self.model = model
        self.dispatcher = dispatcher
        self.state = state
        self._turn_lock = threading.Lock()  # typed and spoken commands share the model
        self._turns = 0
        self._tool_calls = 0

    def run_turn(self, prompt: str) -> None:
        with self._turn_lock:
            self.state.set_message("Thinking...")
            try:
                result = self.model.generate(prompt)
                lines = [str(r) for r in self.dispatcher.dispatch_all(result.tool_calls)]
            finally:
                self.state.set_message("")
            n = len(result.tool_calls)
            self._turns += 1
            self._tool_calls += n
            self.state.add_log("result", "\n".join(
                [prompt, *lines, f"({n} tool call{'s' if n != 1 else ''} · {result.latency_ms:.0f} ms)"]))
            self.state.set_stats({"Last turn": f"{result.latency_ms:.0f} ms", "Turns": self._turns,
                                  "Tool calls": self._tool_calls})

    def on_action(self, control_id: str, value: str | None) -> str | None:
        prompt = (value or "").strip()
        if not prompt:
            raise ActionError("Type a command.")
        if len(prompt) > MAX_PROMPT_LENGTH:
            raise ActionError(f"Commands can be at most {MAX_PROMPT_LENGTH} characters.")
        self.run_turn(prompt)
        return None

    def on_voice_text(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.state.add_log("user", f"(voice) {text}")
        self.state.set_voice("Working...", active=False)
        try:
            self.run_turn(text)
        except Exception as exc:
            logging.exception("Voice command failed")
            self.state.add_log("note", f"Error: {exc}")
        finally:
            self.state.set_voice(SPEAK_PROMPT)


def main() -> None:
    ensure_performance_governor()
    args = parse_args()

    print(f"Loading model from {args.model.name}...")
    model = FunctionGemmaModel(str(args.model))
    state = WebState()
    hardware = HardwareDevice(
        wled=open_wled(args),
        on_async_event=lambda message: state.add_log("note", message),
    )
    dispatcher = Dispatcher(hardware)
    web = FunctionCallingWeb(model, dispatcher, state)

    voice: VoicePipeline | None = None
    try:
        # Prime the prefix cache so the first command from the page is fast.
        print("Warming up...")
        model.generate("hello")

        if args.voice != "off":
            voice = make_voice_pipeline(
                on_text=web.on_voice_text,
                mode=args.voice,
                mic_device=args.mic,
                moonshine_dir=args.moonshine_dir,
            )
            if voice is None:
                print(f"voice unavailable: --voice={args.voice} requires sounddevice + silero-vad-notorch "
                      "and libportaudio.so.2 (install with ../setup/install_portaudio.sh). "
                      "Continuing with the page only.")
            else:
                voice.start()
                state.set_voice(SPEAK_PROMPT)
                print(f"voice: listening (--voice={args.voice}).")

        app = create_app("Function Calling", state=state, controls=CONTROLS, on_action=web.on_action,
                         examples=EXAMPLES)
        serve(app, args.host, args.port)
    finally:
        if voice is not None:
            voice.stop()
            state.set_voice(None)
        dispatcher.cleanup()
        hardware.cleanup()


if __name__ == "__main__":
    main()
