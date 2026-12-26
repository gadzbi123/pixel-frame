#!/bin/sh
# Let the frame listen for "Hello Jarvis" with a USB microphone. Run once: sudo ./install-ears.sh
set -eu

if [ "$(id -u)" -ne 0 ]; then
  echo "Run with sudo: sudo $0" >&2
  exit 1
fi
OWNER=${SUDO_USER:-}
if [ -z "$OWNER" ] || [ "$OWNER" = root ]; then
  echo "Run with sudo from the account that owns the frame." >&2
  exit 1
fi
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case "$PROJECT_DIR/$OWNER" in
  *[!a-zA-Z0-9_./-]*) echo "Unsupported characters in $PROJECT_DIR or $OWNER" >&2; exit 1 ;;
esac

as_owner() { runuser -u "$OWNER" -- "$@"; }
[ -x "$PROJECT_DIR/.venv-ears/bin/python" ] || as_owner python3 -m venv --system-site-packages "$PROJECT_DIR/.venv-ears"
as_owner "$PROJECT_DIR/.venv-ears/bin/pip" install --quiet --disable-pip-version-check "onnxruntime>=1.20"
as_owner "$PROJECT_DIR/.venv-ears/bin/python" "$PROJECT_DIR/ears.py" --fetch

sed -e "s|@PROJECT_DIR@|$PROJECT_DIR|g" -e "s|@USER@|$OWNER|g" \
  "$PROJECT_DIR/pixel-frame-ears.service.in" > /etc/systemd/system/pixel-frame-ears.service
chmod 644 /etc/systemd/system/pixel-frame-ears.service
install -m 644 "$PROJECT_DIR/90-pixel-frame-microphone.rules" /etc/udev/rules.d/
udevadm control --reload
udevadm trigger --action=change --subsystem-match=usb
systemctl daemon-reload
systemctl enable pixel-frame-ears.service
systemctl restart pixel-frame-ears.service
echo "pixel-frame-ears.service is listening. Try the distances with: .venv-ears/bin/python ears.py --test 1 2 3 5"
