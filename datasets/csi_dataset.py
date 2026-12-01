from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing import load_csi_recording, window_csi_amplitudes


class H5CSIDataset(Dataset):
    """PyTorch Dataset that loads .h5 recordings, applies filtering,
    normalizes, and creates sliding window tensors formatted dynamically
    as (Channels, Subcarriers, Time_Steps).
    """

    def __init__(
        self,
        h5_files: list[Path],
        window_size: int = 10,
        stride: int = 2,
        apply_filter: bool = True,
        filter_window: int = 5,
    ):
        self.window_size = window_size
        self.stride = stride

        self.samples = []
        self.labels = []

        self._process_h5_files(h5_files, apply_filter, filter_window)

        if len(self.samples) > 0:
            self.samples = torch.tensor(
                np.array(self.samples), dtype=torch.float32
            )
            self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)

            # Print class distribution to verify balanced dataset loading
            unique, counts = np.unique(self.labels.numpy(), return_counts=True)
            class_counts = dict(zip(unique, counts))
            print(f"Loaded class distribution across windows: {class_counts}")
        else:
            raise ValueError("No valid windowed samples extracted from HDF5 files.")

    def _extract_label(self, h5_path: Path, attrs: dict[str, object]) -> int:
        """Helper to extract action class from HDF5 attributes or path components."""
        # 1. Try reading label attribute if stored inside the HDF5 metadata
        if "label" in attrs:
            return int(attrs["label"])
        if "action" in attrs:
            return int(attrs["action"])

        # 2. Inspect path components from file location upward (excluding root dataset folder)
        parts = [p.lower() for p in h5_path.parts]

        for part in reversed(parts):
            # Ignore parent directory/project folder names that contain 'fall'
            if "falldetection" in part or "main_project" in part:
                continue

            # Check action-specific terms ('nonfall' must be checked before 'fall')
            if "nonfall" in part or "non_fall" in part:
                return 0  # Class 0: Stand / Non-fall / Other
            elif "fall" in part:
                return 3  # Class 3: Fall
            elif "squat" in part:
                return 2  # Class 2: Squat
            elif "walk" in part:
                return 1  # Class 1: Walk
            elif "stand" in part or "sit" in part:
                return 0  # Class 0: Stand / Other

        return 0  # Default fallback

    def _process_h5_files(
        self,
        h5_files: list[Path],
        apply_filter: bool,
        filter_window: int,
    ) -> None:
        for filepath in h5_files:
            amplitudes, attrs = load_csi_recording(filepath)
            label = self._extract_label(filepath, attrs)
            windows, _, _ = window_csi_amplitudes(
                amplitudes,
                window_size=self.window_size,
                stride=self.stride,
                apply_filter=apply_filter,
                filter_window=filter_window,
            )
            self.samples.extend(windows)
            self.labels.extend([label] * len(windows))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx], self.labels[idx]