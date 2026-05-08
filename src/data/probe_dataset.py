"""Dataset and label encoding for probe training.

Handles loading extracted hidden states + labels and converting
to multi-label format for probe training.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ProbeDataset(Dataset):
    """Dataset of (hidden_state, labels) pairs for probe training.

    Loads pre-extracted hidden states from .npy files and labels from JSON.
    """

    def __init__(
        self,
        hidden_states: np.ndarray,
        labels: torch.Tensor,
    ):
        self.hidden_states = torch.from_numpy(hidden_states).float()
        self.labels = labels

    def __len__(self):
        return len(self.hidden_states)

    def __getitem__(self, idx):
        return self.hidden_states[idx], self.labels[idx]


class LabelEncoder:
    """Encode tool names into multi-label binary vectors.

    Supports two modes:
    - tool_selection: which tool(s) were called (multi-label)
    - relevance: binary — was any tool called at all?
    """

    def __init__(self):
        self.tool_to_idx: dict[str, int] = {}
        self.idx_to_tool: dict[int, str] = {}

    def fit(self, labels_list: list[dict]) -> "LabelEncoder":
        """Build vocabulary from labels.

        Each label dict has:
            {"tool_names": ["tool1", "tool2", ...], "called_tools": ["tool1"]}
        """
        all_tools = set()
        for label in labels_list:
            for tool in label.get("tool_names", []):
                if tool:
                    all_tools.add(tool)
        for idx, tool in enumerate(sorted(all_tools)):
            self.tool_to_idx[tool] = idx
            self.idx_to_tool[idx] = tool
        return self

    @property
    def num_labels(self) -> int:
        return len(self.tool_to_idx)

    def encode_tool_selection(self, labels_list: list[dict]) -> torch.Tensor:
        """Encode as multi-label: which tools were called."""
        encoded = torch.zeros(len(labels_list), self.num_labels)
        for i, label in enumerate(labels_list):
            for tool in label.get("called_tools", []):
                if tool in self.tool_to_idx:
                    encoded[i, self.tool_to_idx[tool]] = 1.0
        return encoded

    def encode_relevance(self, labels_list: list[dict]) -> torch.Tensor:
        """Encode as binary: was any tool called?"""
        encoded = torch.zeros(len(labels_list), 1)
        for i, label in enumerate(labels_list):
            if label.get("called_tools"):
                encoded[i, 0] = 1.0
        return encoded

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"tool_to_idx": self.tool_to_idx}, f)

    @classmethod
    def load(cls, path: str) -> "LabelEncoder":
        enc = cls()
        with open(path) as f:
            data = json.load(f)
        enc.tool_to_idx = data["tool_to_idx"]
        enc.idx_to_tool = {int(v): k for k, v in enc.tool_to_idx.items()}
        return enc


def load_probe_data(
    cache_dir: str,
    layer: int,
    task: str = "relevance",
) -> tuple[ProbeDataset, LabelEncoder]:
    """Load hidden states and labels, return dataset + encoder.

    Args:
        cache_dir: directory with hidden_layer_X.npy and labels.json
        layer: which layer index to load
        task: "relevance" (binary) or "tool_selection" (multi-label)

    Returns:
        (dataset, label_encoder)
    """
    cache_path = Path(cache_dir)

    hidden = np.load(cache_path / f"hidden_layer_{layer}.npy")
    with open(cache_path / "labels.json") as f:
        labels_list = json.load(f)

    encoder = LabelEncoder().fit(labels_list)

    if task == "relevance":
        labels = encoder.encode_relevance(labels_list)
    elif task == "tool_selection":
        labels = encoder.encode_tool_selection(labels_list)
    else:
        raise ValueError(f"Unknown task: {task}")

    dataset = ProbeDataset(hidden, labels)
    return dataset, encoder
