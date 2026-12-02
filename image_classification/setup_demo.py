# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Download MobileNetV2 model files from HuggingFace.

    Uses the torq_examples download utilities. Built-in models are downloaded at
    the Hugging Face tag matching ``app_utils/torq_examples/VERSION`` (for
    example ``2.3.0`` -> tag ``v2.3.0``), exactly as the torq_examples demos do.

Usage::

    python setup_demo.py
    python setup_demo.py --model-version v2.3.0   # pin a specific version
    python setup_demo.py --no-update              # download untracked, at HEAD
"""

import sys
import os
import logging
from pathlib import Path
from typing import Final

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# torq_examples' own modules import each other as the top-level ``utils``
# package. Import it the same way (rather than as ``app_utils.torq_examples.utils``)
# so there is a single copy of DownloadError, ModelStatus, etc.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app_utils", "torq_examples"))

from app_utils.demo_utils import run_demo_setup_cli
from app_utils.paths import MODELS_DIR

from utils.download import download_from_hf, hf_file_exists, list_hf_files
from utils.model_setup import download_models

logger = logging.getLogger("image_classification.setup")

_MOBILENETV2_HF_REPO_MAP: Final[dict[str, str]] = {
    "v2": "Synaptics/mobilenet_v2-int8-torq",
}
_MODEL_FILENAME: Final[str] = "MobileNetv2_int8.vmfb"
_LABELS_FILENAME: Final[str] = "labels.json"
_SAMPLES_PREFIX: Final[str] = "samples/"

_MODELS_DIR: Final[str] = "../models"


def _has_required_files(model_dir: Path) -> bool:
    return (model_dir / _MODEL_FILENAME).exists() and (model_dir / _LABELS_FILENAME).exists()


def _download_model_assets(
    repo_id: str,
    base_dir: Path,
    *,
    revision: str | None = None,
) -> list[str]:
    """Download model assets at ``revision``; return the manifest file list."""
    manifest_files = []

    for filename in (_MODEL_FILENAME, _LABELS_FILENAME):
        if not hf_file_exists(repo_id, filename, revision=revision):
            raise FileNotFoundError(
                f"Required file '{filename}' not found in {repo_id} (version {revision or 'latest'})"
            )
        download_from_hf(repo_id, filename, base_dir=base_dir, revision=revision)
        manifest_files.append(filename)

    for sample_file in list_hf_files(repo_id, prefix=_SAMPLES_PREFIX, revision=revision):
        download_from_hf(repo_id, sample_file, base_dir=base_dir, revision=revision)
        manifest_files.append(sample_file)

    return manifest_files


def download_image_classification(
    models: list[str] | None = None,
    *,
    base_dir: str | Path | None = None,
    model_version: str | None = None,
    no_update: bool = False,
    preserve_version: bool = True,
) -> dict[str, Path]:
    """Download/refresh the given MobileNetV2 models; return ``{name: model_dir}``.

    Version selection, ``name:version`` specs and ``no_update`` are handled by
    :func:`utils.model_setup.download_models`: built-in models default to the
    torq_examples version tag, ``model_version`` (e.g. ``"v2.3.0"``) pins one
    explicitly, and ``no_update`` downloads HEAD without tracking.

    ``preserve_version=True`` keeps the version recorded in an existing
    manifest; setup passes ``False`` so it re-resolves the version, so a copy
    that was downloaded untracked or at HEAD is moved onto the torq_examples tag.
    """
    if models is None:
        models = ["v2"]
    if base_dir is None:
        base_dir = _MODELS_DIR
    return download_models(
        _MOBILENETV2_HF_REPO_MAP,
        models,
        files_present=_has_required_files,
        download=_download_model_assets,
        label="image_classification",
        base_dir=base_dir,
        model_version=model_version,
        no_update=no_update,
        preserve_version=preserve_version,
    )


def setup_image_classification(
    image_classification_models: list[str] | None = None,
    model_version: str | None = None,
    no_update: bool = False,
):

    def _download_models():
        download_image_classification(
            image_classification_models,
            base_dir=MODELS_DIR,
            model_version=model_version,
            no_update=no_update,
            preserve_version=False,
        )

    requirements_txt = Path(__file__).parent / "requirements.txt"
    run_demo_setup_cli(
        _download_models, requirements_txt, logger,
        version_map={"torq.runtime": ">=2.3.0"},
        demo_name="image_classification",
    )


if __name__ == "__main__":
    import argparse
    from app_utils.log import add_logging_args, configure_logging

    parser = argparse.ArgumentParser(
        description="Download MobileNetV2 model files.",
    )
    parser.add_argument(
        "--image-classification-models",
        nargs="*",
        default=None,
        help="Image classification model names or HF repo IDs, optionally "
             "'name:version' to pin a version for that model.",
    )
    parser.add_argument(
        "--model-version",
        default=None,
        help="Model version tag to download (default: the torq_examples "
             "version, e.g. v2.3.0). A pinned version is kept in sync with "
             "its own tag but never upgraded.",
    )
    parser.add_argument(
        "--no-update",
        action="store_true",
        help="Download without tracking: no .manifest.json is written, so the "
             "model is never checked for updates (downloads the latest revision "
             "unless a version is pinned).",
    )
    add_logging_args(parser)
    args = parser.parse_args()
    configure_logging(args.logging, args.log_file)
    setup_image_classification(
        args.image_classification_models,
        model_version=args.model_version,
        no_update=args.no_update,
    )
