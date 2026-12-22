#!/bin/bash
# Download the CNN model for reconstruction.tfModelPath and check its SHA-256 sum.
# usage: getMLModel.sh [DIRECTORY, default: ./]     -> DIRECTORY/cnn3prong_v1/
set -euo pipefail
NAME=cnn3prong_v1
SHA256=7c1b1311b31c5cba50e14bb8ba829dddd8eb0a45792a9669e4a38b3dd3aaef0f
URL=${TPCRECO_ML_MODEL_URL:-https://thesis.gustawdaniel.com/models}/$NAME.tar.gz
DIR=${1:-.}
if [ -f "$DIR/$NAME/saved_model.pb" ]; then echo "$DIR/$NAME already exists"; exit 0; fi
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
curl -fsSL --retry 3 --connect-timeout 20 -o "$TMP/$NAME.tar.gz" "$URL"
echo "$SHA256  $TMP/$NAME.tar.gz" | sha256sum -c --quiet
mkdir -p "$DIR"
tar xzf "$TMP/$NAME.tar.gz" -C "$DIR"
echo "Model: $DIR/$NAME"
