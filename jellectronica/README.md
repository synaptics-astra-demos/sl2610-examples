# 🪼 Jellectronica Lite: Coralboard Native Edition

**Turn any video stream into ambient music using real-time AI object detection**, running entirely on the [Synaptics Coralboard SL2619](https://coral.ai/products/).

**Jellectronica *Lite*** watches a video source — by default, the bundled local `jellyfish.mp4` clip, with an optional switch to a [live jellyfish stream from Monterey Bay Aquarium](https://www.youtube.com/watch?v=7N9-FODmuBA) — detects objects using a YOLOv8 model on the **Torq NPU at 30 FPS**, and maps their positions to a musical grid. As creatures move through the frame, they trigger notes, chords, and arpeggios, turning motion into evolving ambient soundscapes.

An optional **MelodyRNN AI accompaniment** layer listens to the triggered notes and generates real-time generative melodies using a pre-trained Magenta LSTM neural network — all running on-device in pure Python/NumPy.

**Everything runs on-device** — NPU inference, AI melody generation, audio synthesis, and visual rendering. No cloud, no host processing.

### Make It Your Own

The detection model and video source are fully configurable. Swap in your own YOLOv8 model and any livestream to turn *anything* into music:

- 🐕 **Your dog at home** — Train a dog detection model, point it at a Google Nest camera. Sit the Coralboard on your desk — every time your dog wanders through the living room, music plays. Your dog is composing for you while you’re at work.
- 🐦 **Birds in your backyard** — Point a camera at a bird feeder with a bird classification model. Each species triggers a different timbre.
- 🚗 **Street traffic** — Mount a camera at a window. Cars become bass notes, pedestrians become chimes, cyclists become arpeggios.
- 🌊 **Waves at the beach** — Any object, any stream, any sound palette.

See [docs/model-conversion.md](docs/model-conversion.md) for how to convert your own YOLOv8 model for the NPU.

---

## 🔧 Hardware Setup


| Component | Required |
|-----------|----------|
| **Synaptics Astra SL2619** | Coralboard or Machina Kit |
| **USB Audio** | Any USB speaker or headset |
| **Display** | Waveshare 7" DSI LCD (optional) |
| **Network** | For installation and the optional `--youtube` livestream mode (not needed for the default local video) |
| **Power** | USB Type C |

## Installation

### Board Firmware

- Astra SDK v2.0+ (Yocto scarthgap, Python 3.12)

### Host Machine Software

- Android Debug Bridge (ADB) from [Android SDK Platform Tools](https://developer.android.com/tools/releases/platform-tools) (recommended)


### Setup the base environment

Clone the repository including submodules, run setup scripts, and install base Python dependencies according to the [Top Level Readme Installation Section](../README.md#installation)

### Change to the example directory

```bash
cd jellectronica
```
### Download models and install dependencies

`setup_demo.py` first installs this example's own `requirements.txt`, then downloads the model files.

Download the files from HuggingFace:

```bash
python setup_demo.py
```
#### Optionally Pair a Bluetooth Device

- If you have the WiFi/BT module, follow the [bluetooth guide](https://synaptics-astra.github.io/doc/v/latest/linux/index.html#using-bluetooth) to pair a bluetooth headset or speaker. 


### 3. Choose Your Display Mode

- Web browser - view it from a computer connected over USB, with no display on the board.
- Display - If you have a DSI display connected, use that.


### 4. Start the App

#### Run it in a web browser

Start the app: 

 ```bash
 python3 run_web.py
 ```

On your computer, forward the port and open the page in a browser:

```bash
adb forward tcp:8080 tcp:8080
```

Then go to `http://localhost:8080`. The server listens only on the board's `localhost`, which is what `adb forward` connects to, so the page isn't reachable from the network. To also reach it at the board's own IP address, run it with `--host`; it finds the address and prints it. `--host <address>` listens on a specific address instead. There is no password, so anyone who can reach that address can watch the video. One browser can view at a time.

The page shows the annotated video, the notes played, the AI accompaniment notes, the jellyfish count and the frame rate.

Audio plays on the board via USB speaker.

#### For display mode

The apps detect the screen orientation. To use a portrait screen, run `./setup/portrait_setup.sh` (see [Device Configuration](../README.md#device-configuration)).

Start the app: 

```bash
python3 run_gui.py
```

It renders directly to the attached DSI display. 

Audio plays through the USB speaker.


---

## How It Works

```
YouTube Live ──→ yt-dlp ──→ cv2.VideoCapture
  (or local video)                │
                          ┌───────▼────────┐
                          │   Torq NPU     │
                          │  YOLOv8 int8   │
                          │  320×320       │
                          │  ~32ms/frame   │
                          └───────┬────────┘
                                  │ detections
                          ┌───────▼────────┐
                          │    Tracker     │
                          │  8×4 grid map  │
                          │  cell triggers │
                          └───────┬────────┘
                                  │
                ┌─────────────────┼─────────────────┐
                │                 │                 │
        ┌───────▼──────┐  ┌──────▼───────┐  ┌─────▼────────┐
        │  SoftSynth   │  │  MelodyRNN   │  │   Display    │
        │  → aplay     │  │  LSTM AI     │  │  DSI / MJPEG │
        │  → USB DAC   │  │  (optional)  │  │  + overlay   │
        └──────────────┘  └──────────────┘  └──────────────┘

```

When a detected object crosses a cell boundary in the 8×4 grid, it triggers a note. Four rows map to different instruments — arpeggios, pads, chords, and bass. The more objects in the frame, the richer the sound. If MelodyRNN is enabled, triggered notes also seed the AI to generate evolving melodic accompaniment.


See [docs/architecture.md](docs/architecture.md) for full technical details.

---

## Video Sources

| Source | Config | Notes |
|--------|--------|-------|
| Local video file (default) | *(no flag needed)* or `--video samples/jellyfish.mp4` | Bundled, no network needed |
| YouTube livestream | `--youtube` | Uses the Monterey Bay Aquarium jelly cam. Requires WiFi + yt-dlp |
| Custom YouTube livestream | `--youtube <URL>` | Any YouTube URL |
| Any HTTP stream | `--video http://...` | HLS, DASH, MJPEG |

`--youtube` takes priority over `--video` when both are given. When YouTube is unavailable (no network or yt-dlp not installed), the system automatically falls back to the bundled `samples/jellyfish.mp4`. If the stream goes black (e.g. aquarium turns off lights), it also falls back automatically.

---

## Customization

### Changing the Video Source

By default `run_web.py` plays the bundled local `samples/jellyfish.mp4` file — no network required. You can switch to the live YouTube feed with `--youtube`, or point at any other local file, IP camera, or stream with `--video`.

**Command line**
```bash
# Live YouTube stream (Monterey Bay Aquarium jelly cam)
python3 run_web.py --youtube

# A different YouTube livestream
python3 run_web.py --youtube https://www.youtube.com/watch?v=YOUR_VIDEO_ID

# IP camera (e.g. Google Nest, RTSP, MJPEG)
python3 run_web.py --video rtsp://192.168.1.100:554/stream

# A different local video file
python3 run_web.py --video /path/to/your/video.mp4
```

## Usage Examples

```bash
# Display mode (DSI display, fullscreen) — defaults to local jellyfish.mp4
python3 run_gui.py
python3 run_gui.py --video ../samples/jellyfish.mp4

# Web browser mode — defaults to local jellyfish.mp4
python3 run_web.py
python3 run_web.py --video ../samples/jellyfish.mp4 --port 8080

# Switch to the live YouTube feed
python3 run_web.py --youtube
python3 run_web.py --youtube https://www.youtube.com/watch?v=YOUR_VIDEO_ID

# Custom video source
python3 run_web.py --video /path/to/your/video.mp4

# Custom detection model
python3 run_web.py --model model/your_model.vmfb

# Audio configuration
python3 run_web.py --audio-driver alsa --alsa-device hw:0,0

# Disable AI accompaniment
python3 run_web.py --no-ai
python3 run_gui.py --no-ai

```


### Seamless Looping (H.264 Elementary Streams)

For a looping application, using standard MP4 files requires the entire application pipeline to briefly restart when the video ends. For perfectly seamless, infinite hardware looping with zero black frames, convert your MP4 to a raw H.264 elementary stream:

```bash
ffmpeg -i your_video.mp4 -vcodec copy -bsf h264_mp4toannexb your_video.h264
```

Then update `DEFAULT_LOCAL_VIDEO` in `run_gui.py` to point to the `.h264` file. GStreamer will continuously loop the raw stream without ever restarting the compositor or dropping a frame.


### Swapping the Detection Model

The default model detects jellyfish, but you can swap in any YOLOv8 model to detect whatever you want.

1. **Train a YOLOv8 model** using [Ultralytics](https://docs.ultralytics.com/) on your chosen objects (dogs, birds, cars, etc.)

2. **Convert it for the NPU** — see [docs/model-conversion.md](docs/model-conversion.md) for the Torq compiler workflow.

3. **Deploy the model**:
   ```bash
   # Copy your converted model to the board
   adb push your_model.vmfb /home/root/sl2610-examples/jellectronica/models/

   # Run with the new model
   python3 run_web.py --model ../models/your_model.vmfb
   ```

The musical grid mapping works with any single-class detection model. Multi-class models will work too — all detected objects trigger notes regardless of class.

---


## Project Structure

```
jellectronica
├── run_web.py                 # Web browser version (MJPEG video + notes)
├── run_gui.py                    # Standalone DSI/HDMI display
├── detector.py               # YOLOv8 — Torq NPU
├── tracker.py                # Multi-object tracker with grid mapping
├── music_engine.py           # Audio engine (5 channels + effects)
├── soft_synth.py             # Built-in synthesizer (pure Python/NumPy)
├── melody_rnn.py             # MelodyRNN AI accompaniment (pure NumPy LSTM inference)
├── requirements.txt          # Python dependencies
├── ../models/moon_jellyfish
│   ├── moon320.vmfb          # Quantized YOLOv8 (int8, NPU)
│   ├── basic_rnn_weights.npz # MelodyRNN weights (Magenta basic_rnn, 12MB)
│   └── moon.json             # Model metadata
├── ../samples/
│   └── jellyfish.mp4            # Fallback jellyfish video (~208MB)
└── docs/
    ├── architecture.md       # Technical architecture deep-dive
    └── model-conversion.md   # How to retrain/convert the YOLOv8 model
 ```

---

## Dependencies

### Pre-installed on Board (Astra SDK OOBE image v2.3 or later)

- Python 3.12
- OpenCV (with FFMPEG)
- GStreamer 1.0 + plugins
- ALSA (audio output)
- Weston compositor

> **Note**: Audio synthesis and AI melody generation are built-in via SoftSynth and MelodyRNN (pure Python/NumPy). No TensorFlow, no Magenta pip package, no additional AI libraries needed.

---

## Content Licensing

Jellyfish video content included in this project is provided courtesy of the Monterey Bay Aquarium and is licensed for non-commercial use only. For more information on commercial-usage terms, please contact the Monterey Bay Aquarium, and we encourage you to visit and support their conservation and education efforts.

## Credits

- **Jellectronica Original Coralboard-Native Version**: [jellectronica-coral](https://github.com/raphdixon/jellectronica-coral) by Raphael Dixon
- **Jellyfish Detection Model**: [seaphony-ml](https://github.com/patrickdmiller/seaphony-ml) by Patrick Miller
- **Live Stream**: [Monterey Bay Aquarium](https://www.youtube.com/watch?v=7N9-FODmuBA) Moon Jelly Cam
- **MelodyRNN Weights**: [Magenta](https://magenta.tensorflow.org/) basic_rnn checkpoint by Google Brain


## License

Apache 2.0 — see [LICENSE](LICENSE).
