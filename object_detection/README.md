# YOLOv8 On-Device Object Detection Guide

This guide describes how to run the YOLOv8n object detection on the **Synaptics Astra SL26xx series** using the Torq/Iree Python runtime. 

## Hardware Setup

This example is compatible with the following hardware:
- Astra Machina SL2610 Dev Kit
- Synaptics Coralboard SL

Machina Dev Kit
- For setup instructions, see the [Setting up the hardware guide](https://synaptics-astra.github.io/doc/v/latest/quickstart/hw_setup.html)

Coralboard
- For setup instructions, see the [Synaptics Coralboard Site](https://developer.synaptics.com/docs/developer-kits/coralboard/sl/get-started)

## Prerequisites
Ensure your board has the following installed:

**Astra SDK "OOBE" Image** (Default):
- [SL2619 OOBE Image](https://github.com/synaptics-astra/sdk/releases)
- The image includes important software components such as `git` and `python3`

## 🔧 Installation
 
### Setup the base environment

Clone the repository including submodules, run setup scripts, and install base Python dependencies according to the [Top Level Readme Installation Section](../README.md#installation)


## 🖼️ Running Object Detection Example

The script applies YOLO-specific preprocessing (letterbox resizing), quantization, inference, and complex post-processing (dequantization, NMS, bounding box scaling).

The apps detect the screen orientation. To use a portrait screen, run `./setup/portrait_setup.sh` (see [Device Configuration](../README.md#device-configuration)).

### Change to the Object Detection directory
```bash
cd object_detection/
```

### Download models and install dependencies

`setup_demo.py` first installs this example's own `requirements.txt`, then downloads the model files.

Download the YoloV8n model files from HuggingFace by running this setup script.

```bash
python setup_demo.py
```

### Run the object detection on an image file

```bash
python3 run_cli.py --image ../samples/dog_bike_car.jpg
```

### Run the object detection on USB camera input or video file

`run_cli.py` also supports video file, USB camera, and RTSP input, with live display and JSON results output. Choose at most one input source flag (`--image`, `--video`, `--camera-device`, or `--rtsp-url`). If you give none, it uses the USB camera, found automatically (`--camera-device auto`).

#### Run with USB camera input

To check available cameras, run the command `v4l2-ctl --list-devices` 

`--camera-device` defaults to `auto`, which picks the first camera found, so you don't need to pass it. To use a specific camera, select a video device such as `/dev/video0`.

```bash
python3 run_cli.py
python3 run_cli.py --camera-device /dev/video0
```

### Run it in a web browser

View the board's camera with detections from a computer connected over USB:

```bash
python3 run_web.py
```

The camera is found automatically. To use a specific one, add `--camera-device /dev/video0`.

On your computer, forward the port and open the page in a browser:

```bash
adb forward tcp:8080 tcp:8080
```

Then go to `http://localhost:8080`. The server listens only on the board's `localhost`, which is what `adb forward` connects to, so the page isn't reachable from the network. To also reach it at the board's own IP address, run it with `--host`; it finds the address and prints it. `--host <address>` listens on a specific address instead. There is no password, so anyone who can reach that address can watch the camera. One browser can view at a time.

### Options

Optionally, you can pass the model, labels, and device. 

```bash
python3 run_cli.py \
  --model ../models/Synaptics/yolov8-od-nano-320-int8-torq/yolo_od.vmfb \
  --labels labels.json \
  --device torq
```

Optionally you can also set the following configurations:
- `--rotate {0,90,180,270}`, Rotate the camera or video feed clockwise (default: 0, no rotation). If your camera is mounted upside down, use `--rotate 180`
- `--flip`, Flip the video input vertically (required depending on the camera orientation)
- `--model`, Path to model (default: ../models/Synaptics/yolov8-od-nano-320-int8-torq/yolo_od.vmfb)
- `--labels`, Path to labels (default: labels.json)
- `--device`, Device to run on (default: torq)
- `--output`, Output video file
- `--json-results`, Output JSON file for detections
- `--camera-width`, USB camera width
- `--camera-height`, USB camera height
- `--camera-fps`, USB camera frame rate
- `--display`, Display annotated frames live
- `--display-sink`, GStreamer video sink for live display


**Command for Coralboard with Sensor Hat Camera and Portrait Display:**
This command optimizes the UI for portrait orientation (letterboxing, title, and stats) while ensuring proper hardware exposure control for Arducam modules.

```bash
python3 run_cli.py \
  --camera-device /dev/video0 \
  --camera-control-device /dev/v4l-subdev2 \
  --rotate 180 \
  --display \
  --exposure-auto 0
```

#### Run with video file input (filesrc)

```bash
python3 run_cli.py --video <your_video>.mp4
```

#### Run with RTSP stream input

To stream from an RTSP source (e.g., IP camera, network stream):

```bash
python3 run_cli.py \
  --rtsp-url rtsp://<camera_ip>:<port>/<stream_path>
```

Example with a common IP camera:
```bash
python3 run_cli.py \
  --rtsp-url rtsp://admin:123456@10.46.130.109:8554/stream0 \
  --display
```

### Model information
The provided model is a quantized version of Yolo v8 Nano from Ultralytics with 320 x 320 input resolution and 80 output classes. The model has been compiled with the [Torq compiler](https://synaptics-torq.github.io/torq-compiler/v/latest/) for optimal performance on the Synaptics Torq and Coral NPU. 

Model Conversion
```
iree-import-tflite yolov8n_full_integer_quant_320_od.tflite -o yolov8n_full_integer_quant_320_od.tosa
```

Model Compilation
```
torq-compile -o yolov8n_full_integer_quant_320_od.vmfb yolov8n_full_integer_quant_320_od.tosa --torq-convert-dtypes --torq-disable-slicing --torq-enable-torq-hl-tiling --torq-enable-transpose-optimization --torq-convert-io-dtype --torq-hw=SL2610
```

## Testing YOLOv8s alternative

  This example also works with YOLOv8 Small. This is a better performing model at the expense of approximately 2x inference time.
  
  To test it out Yolov8 Small, follow these steps:
  - Manually download a compiled model file (e.g. yolov_8n_2.0.0_npu.vmfb) from [Synaptics/yolov8-od-small-320-int8-torq](https://huggingface.co/Synaptics/yolov8-od-small-320-int8-torq) to the `models` directory.
  
  - Update the output quantization parameters in `vision.py` to the following (used by both image and video/camera/RTSP mode).

```python
OUT_SCALE = 0.0051302798092365265
OUT_ZP = -108
```

  - Run the application, passing in the path to the model file.

```bash
  python3 run_cli.py \
  --model ../models/yolov_8n_2.0.0_npu.vmfb
```

## Expected Output

You should see output similar to the following, confirming the model successfully detected objects:

```text
[1/4] Preprocessing...

[2/4] Inference...
Time: 0.0359s

[3/4] Processing...

[4/4] Detections:
  dog             Conf: 0.8934  Box: [133 216 177 322]
  bicycle         Conf: 0.7886  Box: [138 150 425 267]
  car             Conf: 0.6292  Box: [465  76 260  93]
```
