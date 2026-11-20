# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Audio input device selection helpers.

Kept free of heavy dependencies (sounddevice is imported lazily) so that any
demo can use it.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# The PDM microphones are an ALSA capture device with the id "dummy-dmic". Its
# device number differs between boards (hw:0,2 on the Coralboard with the
# Sensor HAT, hw:0,3 on the SL2619 RDK), so it is identified by id, not number.
# PortAudio names it "klamath-asoc: - (hw:0,N)", or "(plughw:0,N)" when
# PA_ALSA_PLUGHW is set, as app_utils.speech does. The other capture devices on
# that card are I2S inputs that fail with an input/output error when nothing is
# attached, and the ALSA "default" input can resolve to one of them, in which
# case audio capture never returns.
_PDM_PCM_ID = "dummy-dmic"
_ALSA_NAME_RE = re.compile(r"\((?:plug)?hw:(\d+),(\d+)\)")


class AudioInputError(RuntimeError):
    """The selected audio input device cannot capture audio."""


def parse_audio_device(raw: str | int | None) -> int | str | None:
    """Convert a command-line device selector for sounddevice.

    A numeric string becomes a device index; any other non-empty string is
    kept as a name (substring). None or an empty string means "choose
    automatically".
    """
    if raw is None or isinstance(raw, int):
        return raw
    raw = raw.strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return raw


def list_input_devices() -> str:
    """Return sounddevice's formatted device list."""
    import sounddevice as sd

    return str(sd.query_devices())


def _is_usb_mic(info) -> bool:
    return info["max_input_channels"] > 0 and "USB" in info["name"].upper()


def _is_pdm_mic(info) -> bool:
    if info["max_input_channels"] <= 0:
        return False
    match = _ALSA_NAME_RE.search(info["name"])
    if match is None:
        return False
    card, device = match.groups()
    try:
        pcm_info = Path(f"/proc/asound/card{card}/pcm{device}c/info").read_text()
    except OSError:
        return False
    return any(
        line.startswith("id:") and _PDM_PCM_ID in line for line in pcm_info.splitlines()
    )


def find_preferred_input_device() -> int | None:
    """Pick a microphone automatically.

    Order of preference: a USB microphone, then the PDM microphones.
    Returns None, after logging a warning, if neither is present.
    """
    try:
        import sounddevice as sd

        devices = list(sd.query_devices())
    except Exception:
        logger.debug("Could not query audio devices", exc_info=True)
        return None
    for matches in (_is_usb_mic, _is_pdm_mic):
        for index, info in enumerate(devices):
            if matches(info):
                return index
    logger.warning(
        "No USB or PDM microphone found; falling back to "
        "the system default input, which may not capture audio. Connect a "
        "microphone or select one with --audio-device."
    )
    return None


def resolve_input_device(device: int | str | None) -> int | str | None:
    """Return the device to open.

    An explicit device is used as given. With None, prefer a USB microphone,
    then the PDM microphones. If neither is present, warn and return
    None so that PortAudio uses the system default input.
    """
    if device is not None:
        return device
    return find_preferred_input_device()
