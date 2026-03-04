"""Generate the same HarmonicPredictor model as CoreML .mlpackage for benchmarking.

Same architecture: 4 → 64 → 128 → 64 → 66, 1x1 convolutions, ReLU activations.
This is what a synth developer would do: train in PyTorch, export via coremltools.
"""
import torch
import torch.nn as nn
import coremltools as ct
import numpy as np

T = 8  # temporal frames

class HarmonicPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = nn.Conv2d(4, 64, 1, bias=False)
        self.conv1 = nn.Conv2d(64, 128, 1, bias=False)
        self.conv2 = nn.Conv2d(128, 64, 1, bias=False)
        self.conv3 = nn.Conv2d(64, 66, 1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv0(x))
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x

model = HarmonicPredictor()
model.eval()

# Trace
example = torch.randn(1, 4, 1, T)
traced = torch.jit.trace(model, example)

# Convert to CoreML
mlmodel = ct.convert(
    traced,
    inputs=[ct.TensorType(name="x", shape=(1, 4, 1, T))],
    outputs=[ct.TensorType(name="y")],
    compute_units=ct.ComputeUnit.ALL,  # Let CoreML decide (ANE preferred)
    minimum_deployment_target=ct.target.macOS15,
)

out_path = "/tmp/HarmonicPredictor.mlpackage"
mlmodel.save(out_path)
print(f"Saved CoreML model to {out_path}")

# Quick validation
pred = mlmodel.predict({"x": np.random.randn(1, 4, 1, T).astype(np.float32)})
print(f"Output shape: {pred['y'].shape}")
print(f"Output sample: {pred['y'].flatten()[:5]}")
