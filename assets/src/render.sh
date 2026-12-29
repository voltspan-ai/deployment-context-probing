#!/bin/sh
# Renders the images of the README with a local Chrome: sh assets/src/render.sh
cd "$(dirname "$0")" || exit 1
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
shot() { "$CHROME" --headless=new --disable-gpu --hide-scrollbars --allow-file-access-from-files --force-device-scale-factor="$4" --default-background-color=00000000 \
  --virtual-time-budget=6000 --window-size="$3" --screenshot="$PWD/../$2" "file://$(pwd | sed 's/ /%20/g')/$1" 2>/dev/null; }
shot banner.html banner.png 1280,440 2
shot "banner.html#social" social-preview.png 1280,640 1
shot how-it-works.html how-it-works.png 1280,716 2
shot results.html results.png 1280,620 2
