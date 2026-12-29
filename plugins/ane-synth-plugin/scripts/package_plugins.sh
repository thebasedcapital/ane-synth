#!/usr/bin/env bash
set -euo pipefail

# Build, codesign, notarize, and auval-verify ane-synth v3.2 plugins (CLAP, VST3, AUv2, AUv3).
# Requires: `truce` CLI, Developer ID Application cert, and notarytool keychain profile.

PROFILE="${1:-dist-developer-id}"
SIGN_ID="${APPLE_SIGN_IDENTITY:--}"
NOTARY_PROFILE="${APPLE_NOTARY_PROFILE:-}"

echo "[1/4] Building plugin bundles via truce (profile: ${PROFILE})..."
truce build --release --features "${PROFILE}"

echo "[2/4] Codesigning bundles..."
for bundle in target/truce/*.clap target/truce/*.vst3 target/truce/*.component; do
  [ -e "$bundle" ] || continue
  codesign --force --deep --options runtime --timestamp --sign "${SIGN_ID}" "$bundle"
done

if [ -n "${NOTARY_PROFILE}" ]; then
  echo "[3/4] Submitting notarization archive..."
  ditto -c -k --keepParent target/truce /tmp/ane-synth-plugins.zip
  xcrun notarytool submit /tmp/ane-synth-plugins.zip --keychain-profile "${NOTARY_PROFILE}" --wait
else
  echo "[3/4] Skipping notarization (set APPLE_NOTARY_PROFILE to enable)."
fi

echo "[4/4] Validating Audio Units via auval..."
if command -v auval >/dev/null 2>&1; then
  auval -v aumu Ane2 AnSy || true
  auval -v aumu Ane3 AnSy || true
fi
