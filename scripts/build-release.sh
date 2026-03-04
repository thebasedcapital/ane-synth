#!/usr/bin/env bash
set -euo pipefail

echo "Building ane-bench (release)..."
cargo build --release -p ane-synth-app --bin ane-bench

echo "Stripping debug symbols..."
strip target/release/ane-bench

echo "Copying to dist/..."
mkdir -p dist
cp target/release/ane-bench dist/ane-bench

SIZE=$(du -sh dist/ane-bench | cut -f1)
echo "Binary size: $SIZE"

cat > dist/README.txt << 'EOF'
ANE-Synth Benchmark
===================
Measures neural audio performance on Apple Neural Engine.

Requirements:
  - Apple Silicon Mac (M1 or later)
  - macOS 15+

Usage:
  ./ane-bench            # visual output
  ./ane-bench --json     # machine-readable JSON output

Optional (CoreML comparison):
  python3.12 bench/gen_coreml_model.py   # generate CoreML model first

Note:
  This uses Apple's private ANE APIs directly — no CoreML, no Python required.
EOF

echo "Created dist/README.txt"

if command -v codesign &>/dev/null; then
    echo "Codesigning..."
    codesign -s - dist/ane-bench
    echo "Codesigned."
else
    echo "codesign not found, skipping."
fi

echo "Done. Output in dist/"
