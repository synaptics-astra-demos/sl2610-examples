# MobileNetV2 On-Device Classification Guide

This guide describes how to run the MobileNetV2 image classification workflow directly on the target board.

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

### Change to the example directory

```bash
cd image_classification
```

### Download models and install dependencies

`setup_demo.py` first installs this example's own `requirements.txt`, then downloads the model files.

Download the MobileNetV2 model files from HuggingFace by running this setup script.

```bash
python setup_demo.py
```

## Running the Image Classification Example on an Image File

```bash
python3 run_cli.py --image ../samples/cat.jpg 
```

Optionally you can also set the following configurations:
- `--model`, Path to model (default: ../models/Synaptics/mobilenet_v2-int8-torq/MobileNetv2_int8.vmfb)
- `--labels`, Path to labels (default: labels.json)
- `--device`, Device to run on (default: torq)
- `--display`, Display annotated image


---

## Run it in a web browser

Classify an image file and view the result from a computer connected over USB, with no display on the board. The page shows the image with the model's top guess drawn on it, and the top five guesses with their scores underneath:

```bash
python3 run_web.py --image ../samples/dog_bike_car.jpg
```

`--image` is required, as with `run_cli.py`. The page only displays the result.

On your computer, forward the port and open the page in a browser:

```bash
adb forward tcp:8080 tcp:8080
```

Then go to `http://localhost:8080`. The server listens only on the board's `localhost`, which is what `adb forward` connects to, so the page isn't reachable from the network. To also reach it at the board's own IP address, run it with `--host`; it finds the address and prints it. `--host <address>` listens on a specific address instead. There is no password, so anyone who can reach that address can see the image and result. One browser can view at a time.

## Expected Output

You should see output similar to the following, confirming the model ran successfully on the board hardware:

```text
[1/4] Preprocessing image...

[2/4] Running model on board...
Time: 7.248ms

[3/4] Processing output...
Warning: Output shape (1, 1000) doesn't match expected (1, 10000). Metadata might be needed.

[4/4] Classification Results:
  1. goldfish, Carassius auratus : 0.593750
  2. starfish, sea star : 0.019531
  3. triceratops : 0.015625
  4. rock beauty, Holocanthus tricolor : 0.011719
  5. cricket : 0.007812

Top Prediction: goldfish, Carassius auratus

```
