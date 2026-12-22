#!/usr/bin/env bash
# Deploys the FRONTIER demo, its own Vercel project with the FastConformer
# second opinion (fetched on first use) (deploy/vercel.sh is the main demo). Deploys the hosted demo to Vercel. Builds a slim copy of the app with the two
# ONNX models bundled (so they don't use the function's /tmp) and faster-whisper
# vendored without PyAV, then deploys that copy. Extra args go to `vercel deploy`.
set -euo pipefail
cd "$(dirname "$0")/.."
FW=1.2.1
PY=${PYTHON:-python3}
export VERCEL_PROJECT_NAME=earwitness-frontier

"$PY" get_models.py
out=$(mktemp -d)
rsync -a --exclude __pycache__ app.py vercel.json .python-version earwitness web samples models "$out"/
cp deploy/requirements.txt "$out"/requirements.txt

"$PY" -m pip download -q --no-deps --only-binary=:all: -d "$out/.wheel" "faster-whisper==$FW"
"$PY" -m zipfile -e "$out"/.wheel/*.whl "$out/.wheel/x"
mv "$out/.wheel/x/faster_whisper" "$out"/
rm -rf "$out/.wheel"
# Only decode_audio needs PyAV, and Earwitness always passes decoded arrays.
sed -i.bak 's/^import av$/av = None  # PyAV is not installed on the hosted demo/' "$out/faster_whisper/audio.py"
rm "$out/faster_whisper/audio.py.bak"
grep -q '^av = None' "$out/faster_whisper/audio.py"

mkdir -p "$out/models/second"
echo https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-fast-conformer-ctc-en-24500-int8.tar.bz2 > "$out/models/second/url.txt"
echo "sherpa-onnx>=1.10" >> "$out/requirements.txt"
[ -d deploy/frontier.vercel ] && cp -R deploy/frontier.vercel "$out/.vercel"
(cd "$out" && ([ -d .vercel ] || vercel link --yes --project earwitness-frontier) && vercel deploy --prod --yes "$@")
[ -d "$out/.vercel" ] && rm -rf deploy/frontier.vercel && cp -R "$out/.vercel" deploy/frontier.vercel
rm -rf "$out"
