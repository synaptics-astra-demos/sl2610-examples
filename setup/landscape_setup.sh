#!/bin/bash
set -e

# Instructions
#   chmod +x landscape_setup.sh
#   ./landscape_setup.sh

DEST="/etc/xdg/weston/weston.ini"
BACKUP="${DEST}.bak"

[[ -f "$DEST" ]] || { echo "ERROR: $DEST not found"; exit 1; }

# Back up once so the original can be restored if needed
if [[ ! -f "$BACKUP" ]]; then
    cp "$DEST" "$BACKUP"
    echo "Backed up original weston.ini to $BACKUP"
fi

# [core]: re-enable Synaptics desktop shell
sed -i 's|^#shell=|shell=|' "$DEST"

# [shell]: restore desktop UI elements
sed -i 's|^#client=|client=|'                              "$DEST"
sed -i 's|^#background-image=|background-image=|'          "$DEST"
sed -i 's|^#background-type=|background-type=|'            "$DEST"
sed -i 's|^#clock-format=|clock-format=|'                  "$DEST"
sed -i 's|^#panel-color=|panel-color=|'                    "$DEST"
sed -i 's|^panel-position=none|panel-position=bottom|'     "$DEST"
sed -i 's|^#img-panel=|img-panel=|'                        "$DEST"
sed -i 's|^#custom-image=|custom-image=|'                  "$DEST"
sed -i 's|^#binding-modifier=|binding-modifier=|'          "$DEST"

# [output]: remove the DSI display's [output] section (added by portrait_setup.sh), back to the default.
# Other outputs, such as the DPI-1 section, are copied through unchanged.
OUTPUT="DSI-1"
AWK_FILE="$(cd "$(dirname "$0")" && pwd)/weston_output.awk"
[[ -f "$AWK_FILE" ]] || { echo "ERROR: $AWK_FILE not found"; exit 1; }
if ! grep -qs '^connected' /sys/class/drm/card*-"$OUTPUT"/status; then
    echo "WARNING: no connected $OUTPUT display found, so Weston will ignore this setting."
    echo "         Connected outputs: $(for s in /sys/class/drm/card*-*/status; do grep -qs '^connected' "$s" && basename "$(dirname "$s")"; done | sed 's/^card[0-9]*-//' | tr '\n' ' ')"
fi
NEW="${DEST}.new"
awk -v action=landscape -v output="$OUTPUT" -f "$AWK_FILE" "$DEST" > "$NEW"
chmod 644 "$NEW"
mv "$NEW" "$DEST"

echo "Patched $DEST with landscape settings"

# Environment variables for apps: remove the ones portrait_setup.sh added. The apps detect
# landscape on their own, and the image's /etc/profile does not set these by default.
sed -i '/^export ORIENTATION=/d'      /etc/profile
sed -i '/^export DISPLAY_WIDTH=/d'    /etc/profile
sed -i '/^export DISPLAY_HEIGHT=/d'   /etc/profile
sed -i '/^export XDG_RUNTIME_DIR=/d'  /etc/profile
sed -i '/^export WAYLAND_DISPLAY=/d'  /etc/profile
echo "Updated /etc/profile"

systemctl restart weston
sleep 3
if ! systemctl is-active --quiet weston; then
    echo "ERROR: Weston failed to start. Restoring original weston.ini ..."
    cp "$BACKUP" "$DEST"
    systemctl restart weston
    echo "Restored. Check: journalctl -u weston -n 50"
    exit 1
fi

echo "Landscape display configured successfully."
