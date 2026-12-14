# Language Translation using Moonshine STT and Gemma3 LLM

This guide describes how to convert audible speech to text and use a large language models to translate phrases to different languages, all running on Astra SL2610-series processors. 

This example uses the following models:

- [Moonshine](https://github.com/moonshine-ai/moonshine), a modern speech-to-text (automatic speech recognition) model designed specifically for efficient, real-time, and low-latency operation. 

- [Gemma 3 270M](https://deepmind.google/models/gemma/gemma-3/), the most lightweight model in Google’s Gemma 3 family, designed specifically for extreme efficiency. 

- [Silero VAD (Voice Activity Detection)](https://github.com/snakers4/silero-vad), a lightweight, high-performance model designed to detect the presence of human speech in audio streams.

The User Interface is based on PyQt6, a set of Python bindings for Qt6.

## Project Structure
```
gemma_translate
├── run_gui.py
├── run_cli.py
├── setup_demo.py
├── requirements.txt
├── README.md
└── fonts/
```

Additionally, code is used from `../app_utils/`. 

## 🔧 Hardware Setup

- Attach a USB microphone to the board. 

- Connect from a PC using ADB or SSH.

- Alternatively, connect a display and USB keyboard/mouse and open a terminal directly. 

**Optional**
- To enable light patterns during operation - **Adafruit Mini Sparkle Motion (6314)** running WLED firmware over USB-CDC and **Adafruit 48-pixel WS2812B ring (2539)** wired to the Sparkle Motion. Enable with `--use-neopixel`.

---

## Installation

### Setup the base environment

Clone the repository including submodules, run setup scripts, and install base Python dependencies according to the [Top Level Readme Installation Section](../README.md#installation)


### Change to the example directory

```bash
cd gemma_translate
```

Install the PortAudio system libraries for microphone input:

```bash
../setup/install_portaudio.sh
```

### Download models and install dependencies

`setup_demo.py` first installs this example's own `requirements.txt`, then downloads the model files.

Download the Moonshine and Gemma3 model files from HuggingFace:

[!WARNING] In mid-June 2026, Synaptics simplified the number of Moonshine model files. If you had previously downloaded the models, we recommend deleting them from `sl2610-examples/models/Synaptics/moonshine-tiny-bf16-torq` before running the next command. Future updates will include version control to eliminate the need going forward.

```bash
python setup_demo.py
```

## Start


### Voice input (default)


No display — use the command line version with voice input:

```bash
python run_cli.py
```

The app picks the microphone automatically: a USB microphone if one is
connected, otherwise the PDM microphones. If neither is present, it prints
a warning and uses the system default input.

To use a specific microphone, pass its sounddevice index or a name (substring):

```bash
python run_cli.py --audio-device 2
python run_cli.py --audio-device "USB"
```

List the available input devices with:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

On these boards, the I2S inputs (for example `hw:0,0` and `hw:0,1`) have nothing attached,
and the ALSA `default` entry can resolve to one of them. Selecting these gives
no audio, and the app stops with an error after a few seconds.

### Text input (no microphone required)

If you do not have a microphone, run in text mode:

```bash
python run_cli.py --text
```

### Run it in a web browser

Translate from a browser on a computer connected over USB, with no display on the board:

```bash
python3 run_web.py
```

Pick the target language, type a phrase and press **Translate**; the translation appears as the model writes it. Add `--voice` to also translate what the board's microphone hears (`--audio-device` selects the microphone). While it is listening, the page shows a microphone icon and "Speak to interact"; the icon dims while it translates. It takes the same model options as `run_cli.py`, plus `--host` and `--port`.

On your computer, forward the port and open the page in a browser:

```bash
adb forward tcp:8080 tcp:8080
```

Then go to `http://localhost:8080`. The server listens only on the board's `localhost`, which is what `adb forward` connects to, so the page isn't reachable from the network. To also reach it at the board's own IP address, run it with `--host`; it finds the address and prints it. `--host <address>` listens on a specific address instead. There is no password, so anyone who can reach that address can use the translator.

### Display mode

The apps detect the screen orientation. To use a portrait screen, run `./setup/portrait_setup.sh` (see [Device Configuration](../README.md#device-configuration)).

Start the GUI version of the app:

```bash
python run_gui.py
```

By default both models use the DMA/dmabuf allocator with device-backed I/O. The
allocator is set separately for each model, in both `run_gui.py` and `run_cli.py`:

- `--moonshine-tda {cpu,dmabuf}` (default `dmabuf`; Moonshine enables device I/O automatically with `dmabuf`)
- `--gemma-tda {cpu,dmabuf}` (default `dmabuf`)
- `--gemma-device-io` / `--no-gemma-device-io` (default enabled)

For example, `python run_gui.py --moonshine-tda cpu --gemma-tda cpu --no-gemma-device-io`
runs both models with the CPU allocator.

> [!NOTE]
> Use the same allocator for both models. Mixing them in one process
> (for example Gemma on `dmabuf` with Moonshine on `cpu`) can fail, and `dmabuf`
> requires device I/O.

## Usage

### Voice mode

Press a number key at any time to switch the target language:

```
Press a listed number to change language:
  1: Spanish
  2: French
  3: German

Speak to translate. Press Ctrl+C to exit.
```

Speak phrases (in English) that are more than a few words but less than 5 seconds. The app will capture your speech and translate it to the selected language.

### Text mode

Type a phrase and press Enter to translate it:

```
Type a phrase and press Enter to translate.
Use /1-/6 to switch language, /q to quit:
  /1: Spanish
  /2: French
  /3: German

→ Good morning, how are you?
[You] Good morning, how are you?
[Translation] Buenos días, ¿cómo estás?
→ /2
[Language changed to: French]
→ Good morning, how are you?
[Translation] Bonjour, comment allez-vous ?
→ /q
```

# Citations

Useful Sensors. “Moonshine: On-Device Speech Recognition.” 2024.
https://github.com/usefulsensors/moonshine

Google DeepMind. “Gemma 3: Open Models by Google.” 2025.
https://ai.google.dev/gemma

Silero Team. “Silero VAD: Voice Activity Detection.” 2021.
https://github.com/snakers4/silero-vad
