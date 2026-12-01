"""Signal transformations used by the preprocessing pipeline."""

import numpy as np

from preprocessing.median_filter import apply_median_filter


def select_subcarrier_trace(amplitudes: np.ndarray, subcarrier: int) -> np.ndarray:
    """Return one channel's time series, using the first antenna when present."""
    if subcarrier < 0 or subcarrier >= amplitudes.shape[0]:
        raise ValueError(
            f"Subcarrier {subcarrier} is out of range for {amplitudes.shape[0]} channels"
        )
    if amplitudes.ndim == 3:
        return amplitudes[subcarrier, :, 0]
    if amplitudes.ndim == 2:
        return amplitudes[subcarrier]
    raise ValueError(
        f"Expected amplitudes shaped (channels, time[, antennas]), got {amplitudes.shape}"
    )


def amplitude_to_decibels(amplitudes: np.ndarray) -> np.ndarray:
    """Convert linear amplitude to dB relative to unit amplitude."""
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    return 20 * np.log10(np.maximum(amplitudes, 1e-12))


def window_csi_amplitudes(
    amplitudes: np.ndarray,
    window_size: int = 30,
    stride: int = 5,
    apply_filter: bool = True,
    filter_window: int = 5,
) -> tuple[list[np.ndarray], list[tuple[int, int]], int]:
    """Filter, normalize, and slice CSI amplitudes into (Channels, Subcarriers, Time_Steps) windows."""
    if apply_filter:
        amplitudes = apply_median_filter(amplitudes, window_size=filter_window)

    amplitudes = amplitudes / 256.0
    num_packets = amplitudes.shape[0]
    windows: list[np.ndarray] = []
    frame_ranges: list[tuple[int, int]] = []

    for start_idx in range(0, num_packets - window_size + 1, stride):
        end_idx = start_idx + window_size
        window = amplitudes[start_idx:end_idx]

        if window.ndim == 2:
            window = np.expand_dims(window.T, axis=0)
        elif window.ndim == 3:
            _, d1, d2 = window.shape
            if d2 in (1, 2, 3, 4) and d1 > d2:
                window = np.transpose(window, (2, 1, 0))
            else:
                window = np.transpose(window, (1, 2, 0))

        windows.append(window)
        frame_ranges.append((start_idx, end_idx))

    return windows, frame_ranges, num_packets