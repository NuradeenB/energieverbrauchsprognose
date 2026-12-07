#!/bin/sh
# Erzeugt docs/ergebnisbericht.pdf aus ergebnisbericht.md (benötigt pandoc und Google Chrome)
set -e
cd "$(dirname "$0")"
pandoc ergebnisbericht.md -s --embed-resources --metadata pagetitle=Ergebnisbericht -c bericht.css -o ergebnisbericht.html
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=ergebnisbericht.pdf ergebnisbericht.html 2>/dev/null
rm ergebnisbericht.html
