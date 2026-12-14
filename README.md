# Synaptics Astra SL2610 Series AI Examples

This repository provides AI example applications for the **Synaptics Astra SL2610** series with **Synaptics Torq with Coral NPU**. Follow the instructions below to set up your environment and run various AI examples in few minutes. Most examples offer a **headless** or **display** version.

## Supported Hardware
- [Astra Machina SL2619 Development Kit](https://www.synaptics.com/products/embedded-processors/sl2610-product-line#devKit)
- [Synaptics Coralboard SL 2GB (SL2619)](https://developer.synaptics.com/docs/developer-kits/coralboard/sl/datasheet)


## Learn more about Synaptics Astra by visiting:

- [Astra](https://www.synaptics.com/products/embedded-processors) – Explore the Astra AI platform.
- [AI Developer Zone](https://developer.synaptics.com/) – Find step-by-step tutorials and resources.

## Torq Compiler & Runtime

The Torq compiler is based on the MLIR framework and IREE runtime. The examples use the Torq compiler to optimize models to run efficiently on the Torq NPU. [Torq Documentation](https://synaptics-torq.github.io/torq-compiler/v/latest) 
    
Tested Torq compiler & runtime in this release: 
- [Synaptics Torq v2.3.2](https://github.com/synaptics-torq/torq-compiler/releases/tag/v2.3.2) 

## Setting up your hardware

- For the Machina Kit - see the [Setting up the hardware](https://synaptics-astra.github.io/doc/v/latest/quickstart/hw_setup.html) guide.

- For the Coralboard SL - see the [Getting Started](https://developer.synaptics.com/docs/developer-kits/coralboard/sl/get-started) guide. 


## 🔧 Installation

### Update the Operating System

The applications in this repository were tested with the following version of the Astra SDK (Yocto-Project Linux):

**Coralboard Google I/O Edition (boots from eMMC)
- **scarthgap_6.12_v2.5.0** - [Relases Page](https://github.com/synaptics-astra/sdk/releases/tag/scarthgap_6.12_v2.5.0)

**Coralboard SL** (boots from SD Card) & **Machina SL2610** (boots from eMMC)
- **scarthgap_6.12_v2.7.0** - [Releases Page](https://github.com/synaptics-astra/sdk/releases/tag/scarthgap_6.12_v2.7.0)


From the appropriate release page, locate the Out of Box Experience (OOBE) Image for your board and follow the update guide. 

- For the Astra Machina SL2610 Kit:
    - Locate and download the image downloader script for **Image for sl2619_oobe_scarthgap**

    - Follow the [Astra Update Guide](https://synaptics-astra.github.io/doc/v/latest/linux/index.html#running-astra-update) to update the eMMC on the board. 


- For the Coralboard *Google I/O Edition* from Google I/O 2026: 

    - Locate and download the image downloader script for **Image for sl2619_coralboard_oobe_scarthgap**

    - Follow the [Astra Update Guide](https://synaptics-astra.github.io/doc/v/latest/linux/index.html#running-astra-update) to update the eMMC 


- For the Coralboard SL 2GB: 
    - Locate and download the pre-built SD card image at: **SD card image for sl2619_coralboard_oobe_scarthgap**

    - Follow the guide at [Updating Astra SDK (Linux) image](https://developer.synaptics.com/docs/developer-kits/coralboard/sl/user-guide#updating-astra-sdk-linux-image) to get a bootable SD Card image


### Connect to the SL2610 

Power up the SL2610 kit and open a terminal - using ADB or other method. See hardware setup guide for details.    

### Connect to the network

To enable online example updates and installation of dependencies, it is recommended to connect the kit to the network. See board-specific hardware setup guide for details. 

There are three ways to connect an Astra development kit to the network.
1. Ethernet (Astra Machina only)
2. Network Sharing over USB (Astra SDK 2.3 and later) [Read More](https://developer.synaptics.com/docs/developer-kits/coralboard/sl/user-guide#connect-to-a-network-over-usb)
3. WiFi/BT Module (Ampak AP12611_M2 with SYN43711) [Read More](https://developer.synaptics.com/docs/developer-kits/coralboard/sl/user-guide#attach-wifibluetooth-module-optional)

#### Network sharing over USB from a Linux host

The user guide covers Windows and macOS. On a Linux host with NetworkManager, the board's USB link appears as an `enx<mac>` interface that stays at "connecting (getting IP configuration)" until the host shares its connection on it.

On the host, find the interface and share the connection (this applies to the live link only):

```bash
nmcli -t device status | grep enx
nmcli device modify <enx-interface> ipv4.method shared ipv6.method ignore
```

On the board, request an address on `usb0`:

```bash
udhcpc -i usb0
```

#### Set the clock

The board boots with a stale clock until time sync completes. If time sync ran before the network was up, `git clone` and `pip install` fail with `SSL certificate problem: certificate is not yet valid`. Restart time sync once the network is connected, and check the date:

```bash
systemctl restart systemd-timesyncd
date
```

### Clone the Repository


Change to the home directory. Always work out of the home directory.

> **⚠️ Warning:** `/home/root` is on a different partition than the root directory (`/`). The root partition has limited space, so cloning the repository or storing models/data outside of `/home/root` can cause the device to run out of space. On the Coralboard SL image (`scarthgap_6.12_v2.6.1`), `/` is about 98% full out of the box, with roughly 30 MB free.

```bash
cd /home/root/
```



Clone the repository and its torq-examples submodule using the following command:

```bash
git clone --recurse-submodules https://github.com/synaptics-astra-demos/sl2610-examples
```
Navigate to the Repository Directory:

```bash
cd sl2610-examples
```

If you already cloned the repository without submodules, initialize them once:

```bash
git submodule update --init --recursive
```

### Getting Updates

To update an existing clone with the latest changes, including the torq-examples submodule:

```bash
git pull
git submodule update --init --recursive
```

### Setup Python Environment

To get started, run the setup script from the repository root:

```bash
./setup_demos.sh
source .venv/bin/activate
```

It initializes the torq-examples submodule, creates the `.venv` virtual environment, installs the dependencies shared by the examples and installs the PortAudio libraries. It is safe to re-run.

If **offline**, install from the `wheelhouse/` folder instead (it holds the shared dependencies, so Object Detection and Image Classification work fully offline). The submodule must already be cloned:

```bash
./setup_demos.sh --offline
source .venv/bin/activate
```

An example that needs more lists it in its own `requirements.txt`, and its `setup_demo.py` installs it before downloading the models. Those extras are mostly not in the wheelhouse, so they need a network connection.

## Device Configuration

Some demos require kernel modules, native libraries, or display configuration to be installed on the device. 


Installer scripts are provided:


| Script | Type | Description | Require Reboot? | 
|--------|--------|-------------|------|
| `install_portaudio.sh` | Required | Install PortAudio shared libraries for microphone demos | No | 
| `portrait_setup.sh` | Optional | Configure portrait display orientation for the MIPI DSI display (`DSI-1`); other outputs in `weston.ini`, such as `DPI-1`, are left alone (recommended if you connect a MIPI DSI display)| No | 
| `landscape_setup.sh` | Optional | Return the display to the default landscape configuration (undoes `portrait_setup.sh`) | No | 
| `patch_usb_cdc.sh` | Optional | Install USB CDC/serial modules (For Neopixel controller support) | Yes | 

`setup_demos.sh` already runs `install_portaudio.sh`. Run the optional scripts one at a time:

Optional:
```bash
./setup/portrait_setup.sh
./setup/patch_usb_cdc.sh
```

To switch the display back to landscape after running `portrait_setup.sh`:
```bash
./setup/landscape_setup.sh
```
Both display scripts restart the display server. `portrait_setup.sh` adds a rotation for the `DSI-1` output to `weston.ini` and sets `ORIENTATION`, `DISPLAY_WIDTH` and `DISPLAY_HEIGHT` in `/etc/profile`; `landscape_setup.sh` removes what it added, restoring the default. Open a new terminal (or reboot) before launching an app.

Apps set the display environment variables themselves. For the screen size they use, in order: `DISPLAY_WIDTH`/`DISPLAY_HEIGHT`, `ORIENTATION`, the rotation in `/etc/xdg/weston/weston.ini`, and otherwise 800x480 landscape.


## Examples

Check out the README.md files in each of the example folders. 

- [object_detection](object_detection/README.md) - detect objects with YoloV8
- [face_id](face_id/README.md) - face detection, recognition, and enrollment
- [image_classification](image_classification/README.md) - classify images with MobileNetV2
- [speech_to_text](speech_to_text/README.md) - capture speech sentences with Moonshine
- [speech_to_text_streaming](speech_to_text_streaming/README.md) - capture speech word-by-word with Moonshine V2
- [gemma_translation](gemma_translate/README.md) - translate text to other languages using Gemma3
- [scene_description](scene_description/README.md) - describe a camera photo with LiquidAI LFM2-VL
- [function_calling](Function_calling/README.md) - control a device with natural language
- [jellectronica](jellectronica/README.md) - turn a video stream into ambient music with Melody RNN

### Using the examples from a web browser

These examples have a `run_web.py` that shows the app in a browser on your computer, so the board needs no display: object_detection, face_id, image_classification, scene_description, gemma_translate, function_calling and jellectronica. With the board connected over adb, run `python3 run_web.py` in the example's folder, then on your computer run `adb forward tcp:8080 tcp:8080` and open `http://localhost:8080`. The page has no password, so anyone who can reach it can use it. See each example's README for its controls and options.


## Testing the Examples

`tests/smoke_cli_apps.py` runs each example's command-line version with its default arguments on the board and reports PASS, FAIL, or SETUP (a model or package is missing). Run `./setup_demos.sh` first, then run the test from the repository root with the virtual environment active:

```bash
python tests/smoke_cli_apps.py
```

It runs each app's `setup_demo.py` (which installs the app's extra requirements and downloads its models) before testing it, so it needs network access and about 1.5 GB of free disk space. Useful options:

- `--only <name> ...` runs only the named apps, `--skip <name> ...` leaves some out, and `--list` shows the names
- `--skip-setup` skips the `setup_demo.py` step (offline runs, or repeat runs)
- `--strict` counts SETUP results as failures

Apps that need a microphone, camera, or display (the GUIs) are not covered. jellectronica is tested through its web version, `run_web.py`.


## Auto-start with Systemd (GUI Demos)

For the GUI versions of the demos (Object Detection, Gemma Translate, etc), systemd unit templates are provided in each demo's directory. These units assume the project is installed at `/home/root/sl2610-examples` by default.

To generate and install a service:
```bash
cd <demo_dir>
bash scripts/install-service.sh [--root /path/to/sl2610-examples]
```

This will generate a `.service` file from the template and, if run as root on the target device, install it to `/etc/systemd/system/`.


## Resources

- [Astra](https://www.synaptics.com/products/embedded-processors) – Explore the Astra AI platform.
- [AI Developer Zone](https://developer.synaptics.com/) – Find step-by-step tutorials and resources.
- [Astra SDK (Linux)](https://synaptics-astra.github.io/doc/v/latest/) - Customize your image. 
- [Torq Compiler Documentation](https://synaptics-torq.github.io/torq-compiler/v/latest) - Compile and optimize models for powerful and efficient Edge AI performance. 

## Build Something Awesome!
Great technology becomes meaningful when used to make the world a better place. We are here to support you.

If you are stuck or find an issue, please raise a support ticket in the [Astra Support Portal](https://synacsm.atlassian.net/servicedesk/customer/portal/543).
