# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Gemma translation in a web browser.

Type a phrase on the page and pick the target language; the translation appears
as the model writes it. With --voice the board's microphone is used as well:
what it hears is translated and shown on the page.

Usage:
    python3 run_web.py
    python3 run_web.py --voice --language French --port 8080
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading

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

from app_utils.log import configure_logging
from app_utils.npu import cleanup_npu_after_inference, setup_npu_for_inference
from app_utils.web import ActionError, WebState, create_app, serve
from gemma_translate.common_args import LANGUAGES, add_common_translation_args
from gemma_translate.run_cli import (
    build_speech_recognizer,
    build_translation_service,
    initial_language,
    transcript_is_accepted,
)

logger = logging.getLogger(__name__)

MAX_PHRASE_LENGTH = 1000
SPEAK_PROMPT = "Speak to interact"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemma translation with a web UI.")
    add_common_translation_args(parser)
    parser.add_argument("--voice", action="store_true",
                        help="Also translate what the board's microphone hears.")
    parser.add_argument("--hide-stats", action="store_true", help="Do not show STT/LLM inference stats.")
    parser.add_argument("--host", nargs="?", const="auto",
                        help="Also listen on the board's network address, or on HOST if given (default: localhost only)")
    parser.add_argument("--port", type=int, default=8080)
    return parser.parse_args()


def parse_audio_device(value: str | None) -> int | str | None:
    """The microphone to use: an index, a name, or None for the system default."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return value


class TranslateWeb:
    def __init__(self, args, translator, state: WebState):
        self.args = args
        self.translator = translator
        self.state = state
        self._language = initial_language(args.language)
        self._language_lock = threading.Lock()
        self._translate_lock = threading.Lock()  # one translation at a time, typed or spoken
        self._stop = threading.Event()
        self._voice_thread: threading.Thread | None = None
        self._recognizer = None

    @property
    def controls(self) -> list[dict]:
        names = [language.display_name for language in LANGUAGES.values()]
        return [
            {"id": "language", "kind": "select", "label": "Translate to", "options": names,
             "value": self._language.display_name},
            {"id": "phrase", "kind": "text", "label": "Phrase", "button": "Translate",
             "placeholder": "Type something to translate"},
        ]

    def translate(self, text: str) -> None:
        with self._language_lock:
            language = self._language
        with self._translate_lock:
            self.state.set_field("You", text)
            self.state.set_field("Translation", "...")
            self.state.set_message(f"Translating to {language.display_name}...")
            try:
                result = self.translator.translate(
                    text,
                    target_language=language.prompt_name,
                    on_partial=lambda partial: self.state.set_field("Translation", partial.strip() or "..."),
                )
            except Exception:
                self.state.set_field("Translation", "")
                raise
            finally:
                self.state.set_message("")
            self.state.set_field("Translation", result.text or "(empty)")
            if not self.args.hide_stats:
                self.state.set_stats({"Gemma": result.stats.fmt(verbose=False)})
            self.state.add_log("result", f"{text}\n→ {language.display_name}: {result.text}")

    def on_action(self, control_id: str, value: str | None) -> str | None:
        if control_id == "language":
            for language in LANGUAGES.values():
                if language.display_name == value:
                    with self._language_lock:
                        self._language = language
                    return f"Translating to {language.display_name}."
            raise ActionError("Unknown language.")
        text = (value or "").strip()
        if not text:
            raise ActionError("Type a phrase.")
        if len(text) > MAX_PHRASE_LENGTH:
            raise ActionError(f"Phrases can be at most {MAX_PHRASE_LENGTH} characters.")
        self.translate(text)
        return None

    # ---- board microphone ----

    def start_voice(self) -> None:
        self._recognizer = build_speech_recognizer(
            self.args, audio_device=parse_audio_device(self.args.audio_device))
        self._voice_thread = threading.Thread(target=self._listen, name="voice", daemon=True)
        self._voice_thread.start()

    def _listen(self) -> None:
        recognizer = self._recognizer
        try:
            with recognizer:
                while not self._stop.is_set():
                    self.state.set_voice(SPEAK_PROMPT)
                    transcript = recognizer.listen_once(stop_event=self._stop)
                    if transcript is None:
                        break
                    accepted, _reason = transcript_is_accepted(transcript, min_words=self.args.min_words)
                    if not accepted:
                        continue
                    self.state.set_voice("Translating...", active=False)
                    try:
                        self.translate(transcript.text.strip())
                    except Exception as exc:
                        logger.exception("Translation failed")
                        self.state.add_log("note", f"Error: {exc}")
                    finally:
                        recognizer.drain()
        except Exception as exc:
            logger.exception("Microphone failed")
            self.state.set_error(f"Microphone stopped: {exc}")
        finally:
            self.state.set_voice(None)  # no longer listening

    def stop_voice(self) -> None:
        self._stop.set()
        if self._recognizer is not None:
            self._recognizer.source.stop()
        if self._voice_thread is not None:
            self._voice_thread.join(timeout=2.0)


def main():
    args = parse_args()
    configure_logging(args.logging)
    try:
        if not args.no_npu_clock:
            setup_npu_for_inference()
        state = WebState()
        web = TranslateWeb(args, build_translation_service(args), state)
        if args.voice:
            web.start_voice()
        app = create_app("Translate", state=state, controls=web.controls, on_action=web.on_action)
        try:
            serve(app, args.host, args.port)
        finally:
            web.stop_voice()
    finally:
        if not args.no_npu_clock:
            cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
