#!/bin/sh
# Erzeugt die Diagramme aus ihrem Quelltext ("Diagrams as Code").
# Voraussetzung: brew install d2 plantuml
set -e
cd "$(dirname "$0")"
d2 architektur.d2 ../architektur.png
d2 architektur.d2 ../architektur.svg
plantuml -tpng -o .. ablauf.puml
plantuml -tsvg -o .. ablauf.puml
echo "Diagramme erzeugt: docs/architektur.{png,svg}, docs/ablauf.{png,svg}"
