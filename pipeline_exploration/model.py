"""Tiny 2-layer MLP w/ ReLU, used across all pipeline-exploration stages.

Shapes kept small (32x64 input) so dumped IR stays short and readable.
"""
import torch
import torch.nn as nn


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 16)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


BATCH = 32
IN_FEATURES = 64


def get_model_and_inputs():
    torch.manual_seed(0)
    model = TinyMLP().eval()
    example_inputs = (torch.randn(BATCH, IN_FEATURES),)
    return model, example_inputs
