#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

# Set up the environment shared by all the examples: initialize the torq-examples
# submodule, create .venv, install the top-level requirements into it and install
# the PortAudio libraries. Safe to re-run.
#
# Usage:
#   ./setup_demos.sh
#   ./setup_demos.sh --offline   # install from wheelhouse/, no network
#
# Then activate the environment and run the setup_demo.py of the example you
# want, which installs that example's extra requirements and downloads its models.

set -euo pipefail

usage() {
    echo "Usage: $0 [--offline]"
}

OFFLINE=0
for arg in "$@"; do
    case "$arg" in
        --offline) OFFLINE=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

cd "$(dirname "$0")"

if [[ $OFFLINE -eq 0 ]]; then
    git submodule update --init --recursive
elif [[ ! -f app_utils/torq_examples/VERSION ]]; then
    echo "ERROR: the torq-examples submodule is missing and cannot be fetched offline." >&2
    echo "Connect to the network and run: git submodule update --init --recursive" >&2
    exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv --system-site-packages
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [[ $OFFLINE -eq 0 ]]; then
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
else
    python -m pip install --no-index --find-links=./wheelhouse -r requirements.txt
fi

DONE="Setup complete."
if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "aarch64" && $EUID -eq 0 ]]; then
    ./setup/install_portaudio.sh
else
    echo "WARNING: skipping PortAudio: run ./setup/install_portaudio.sh as root on the board."
    DONE="Setup complete, except PortAudio."
fi

echo
echo "${DONE} Next, activate the environment:"
echo "    source $(pwd)/.venv/bin/activate"
