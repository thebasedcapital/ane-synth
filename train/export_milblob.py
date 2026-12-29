#!/usr/bin/env python3
"""Zero-Xcode MILBlob v2 binary writer & `.anesynth` open bundle exporter.

Writes canonical Apple Neural Engine `weight.bin` binaries (`0xDEADBEEF` 64-byte
chunk headers, 64-byte alignment, `(out, in, 1, 1)` FP16 layout) with zero
`coremltools` and zero Xcode dependencies.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SENTINEL = 0xDEADBEEF
FP16_TAG = 0x08
FP16_CLAMP = 1e4


def to_ane_conv1x1_fp16(arr: np.ndarray) -> np.ndarray:
    """Validate finiteness, clamp to [-1e4, 1e4], and pack as contiguous (out, in, 1, 1) fp16."""
    arr = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Weight tensor contains NaN or Inf")
    arr = np.clip(arr, -FP16_CLAMP, FP16_CLAMP)
    if arr.ndim == 2:
        arr = arr[:, :, None, None]
    return np.ascontiguousarray(arr, dtype=np.float16)


class MILBlobWriter:
    """Packs named FP16 tensors into a single ANE-compatible MILBlob v2 `weight.bin`."""

    def __init__(self) -> None:
        self._buf = bytearray(64)
        self._buf[0] = 0x01
        self._buf[4] = 0x02
        self.entries: List[Dict] = []

    def add_tensor(self, name: str, arr: np.ndarray) -> int:
        fp16 = to_ane_conv1x1_fp16(arr)
        pad = (64 - (len(self._buf) % 64)) % 64
        if pad:
            self._buf.extend(b"\x00" * pad)

        offset = len(self._buf)
        payload = fp16.tobytes(order="C")
        data_offset = offset + 64

        hdr = bytearray(64)
        struct.pack_into("<I", hdr, 0, SENTINEL)
        hdr[4] = 0x01  # chunk version 1
        hdr[10] = FP16_TAG
        struct.pack_into("<I", hdr, 12, len(payload))
        struct.pack_into("<I", hdr, 16, data_offset)

        self._buf.extend(hdr)
        self._buf.extend(payload)

        self.entries.append(
            {
                "name": name,
                "offset": offset,
                "data_offset": data_offset,
                "size_bytes": len(payload),
                "shape": list(fp16.shape),
                "dtype": "fp16",
            }
        )
        return offset

    def to_bytes(self) -> bytes:
        return bytes(self._buf)


def read_milblob_tensor(blob: bytes, offset: int, shape: Tuple[int, ...]) -> np.ndarray:
    """Roundtrip reader verifying 0xDEADBEEF sentinel, FP16 tag, and payload length."""
    sentinel = struct.unpack_from("<I", blob, offset)[0]
    if sentinel != SENTINEL:
        raise ValueError(f"Bad sentinel 0x{sentinel:08X} at offset {offset}")
    if blob[offset + 10] != FP16_TAG:
        raise ValueError(f"Unexpected dtype tag 0x{blob[offset + 10]:02X}")
    size_bytes = struct.unpack_from("<I", blob, offset + 12)[0]
    data_offset = struct.unpack_from("<I", blob, offset + 16)[0]
    raw = blob[data_offset : data_offset + size_bytes]
    return np.frombuffer(raw, dtype=np.float16).reshape(shape)


def export_anesynth_bundle(
    bundle_dir: Path,
    weights: Dict[str, np.ndarray],
    model_name: str = "ane-synth-v3",
) -> Path:
    """Write a complete `.anesynth` open bundle directory."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "weights").mkdir(exist_ok=True)
    (bundle_dir / "presets").mkdir(exist_ok=True)
    (bundle_dir / "deltas").mkdir(exist_ok=True)

    writer = MILBlobWriter()
    for name, arr in weights.items():
        writer.add_tensor(name, arr)

    weight_bytes = writer.to_bytes()
    (bundle_dir / "weights" / "weight.bin").write_bytes(weight_bytes)

    manifest = {
        "schema_version": "3.0.0",
        "bundle_format": "anesynth",
        "model": {
            "name": model_name,
            "compute_layout": "NCHW_CONV1X1_FP16",
            "n_harmonics": 64,
            "n_noise_bands": 65,
        },
        "milblob": {
            "version": 2,
            "sentinel": "0xDEADBEEF",
            "header_bytes": 64,
            "alignment_bytes": 64,
            "first_blob_offset": 64,
            "blobs": writer.entries,
        },
        "quantization": {
            "method": "ste_clamp",
            "clamp_range": [-FP16_CLAMP, FP16_CLAMP],
            "qat_start_fraction": 0.85,
        },
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return bundle_dir


def self_test() -> None:
    rng = np.random.default_rng(42)
    w1 = rng.standard_normal((256, 16)).astype(np.float32) * 0.2
    w2 = rng.standard_normal((144, 256)).astype(np.float32) * 0.1
    writer = MILBlobWriter()
    off1 = writer.add_tensor("w_stem", w1)
    off2 = writer.add_tensor("w_head", w2)
    blob = writer.to_bytes()

    assert off1 == 64, f"expected first offset 64, got {off1}"
    assert off2 % 64 == 0, f"expected 64-byte alignment, got {off2}"
    r1 = read_milblob_tensor(blob, off1, (256, 16, 1, 1))
    r2 = read_milblob_tensor(blob, off2, (144, 256, 1, 1))
    assert np.array_equal(r1, to_ane_conv1x1_fp16(w1))
    assert np.array_equal(r2, to_ane_conv1x1_fp16(w2))
    print(f"PASS: MILBlob v2 roundtrip ({len(blob)} bytes, offsets=[{off1}, {off2}])")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Zero-Xcode MILBlob v2 exporter for ane-synth")
    ap.add_argument("--self-test", action="store_true", help="Run binary roundtrip self-test")
    args = ap.parse_args()
    if args.self_test:
        self_test()
