# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Single-command launcher for the Qt face enrollment application."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app_utils.display import enable_wayland_display
from face_id.src.infer import main


if __name__ == "__main__":
    # Ensure Qt starts with UTF-8 locale and expected board Wayland session.
    os.environ["LC_ALL"] = "en_US.utf8"
    os.environ["LANG"] = "en_US.utf8"
    enable_wayland_display(qt=True)

    main()
