from pathlib import Path
import h5py
import numpy as np
import torch

from models.ted_bilstm_transformer import TedNetBiLSTMTransformer
from preprocessing.io import load_csi_amplitudes
from preprocessing.median_filter import apply_median_filter


class FallDetector:
    """Binary Temporal Event Aggregation Engine for WiFi CSI Fall Detection."""

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/best_model.pth",
        device: str = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else (checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint)
        )

        # 1. Auto-detect input channels
        in_channels = 1
        for k, v in state_dict.items():
            if "weight" in k and len(v.shape) == 4:
                in_channels = v.shape[1]
                break

        # 2. Auto-detect output classes
        num_classes = 4
        for k, v in reversed(list(state_dict.items())):
            if "weight" in k and len(v.shape) == 2:
                num_classes = v.shape[0]
                break

        self.fall_class_idx = 3 if num_classes == 4 else 1

        self.model = TedNetBiLSTMTransformer(
            in_channels=in_channels,
            cnn_feature_dim=384,
            lstm_hidden_dim=192,
            num_lstm_layers=2,
            nhead=8,
            num_transformer_layers=2,
            num_classes=num_classes,
            dropout=0.3,
        ).to(self.device)

        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict_file(
        self,
        h5_path: Path,
        window_size: int = 30,
        stride: int = 5,
        filter_window: int = 5,
        min_consecutive_fall_windows: int = None,
    ) -> dict:
        """Processes .h5 recording and returns binary Fall / Non-Fall prediction."""
        h5_path = Path(h5_path)
        if not h5_path.exists():
            raise FileNotFoundError(f"Recording file not found: {h5_path}")

        # Automatically scale required consecutive windows based on overlap stride
        if min_consecutive_fall_windows is None:
            min_consecutive_fall_windows = max(4, int(window_size / stride))

        amplitudes = load_csi_amplitudes(h5_path)
        amplitudes = apply_median_filter(amplitudes, window_size=filter_window)
        amplitudes = amplitudes / 256.0

        num_packets = amplitudes.shape[0]
        if num_packets < window_size:
            return {
                "file_name": h5_path.name,
                "error": f"File has only {num_packets} frames (requires {window_size}).",
            }

        window_results = []
        fall_probs = []

        with torch.no_grad():
            window_idx = 0
            for start_idx in range(0, num_packets - window_size + 1, stride):
                end_idx = start_idx + window_size
                window = amplitudes[start_idx:end_idx]

                if window.ndim == 2:
                    window = np.expand_dims(window.T, axis=0)
                elif window.ndim == 3:
                    _, d1, d2 = window.shape
                    if d2 in [1, 2, 3, 4] and d1 > d2:
                        window = np.transpose(window, (2, 1, 0))
                    else:
                        window = np.transpose(window, (1, 2, 0))

                input_tensor = (
                    torch.tensor(window, dtype=torch.float32)
                    .unsqueeze(0)
                    .to(self.device)
                )

                logits = self.model(input_tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

                pred_class = int(np.argmax(probs))
                is_fall_pred = pred_class == self.fall_class_idx
                f_prob = float(probs[self.fall_class_idx])

                fall_probs.append(f_prob)
                window_results.append(
                    {
                        "window_index": window_idx,
                        "start_frame": start_idx,
                        "end_frame": end_idx,
                        "is_fall": is_fall_pred,
                        "fall_prob": f_prob,
                    }
                )
                window_idx += 1

        total_windows = len(window_results)

        # Count max consecutive fall windows
        consecutive_falls = 0
        max_consecutive_falls = 0
        current_streak_probs = []
        max_streak_probs = []

        for w in window_results:
            if w["is_fall"]:
                consecutive_falls += 1
                current_streak_probs.append(w["fall_prob"])
                if consecutive_falls > max_consecutive_falls:
                    max_consecutive_falls = consecutive_falls
                    max_streak_probs = list(current_streak_probs)
            else:
                consecutive_falls = 0
                current_streak_probs = []

        mean_fall_prob = float(np.mean(fall_probs))
        mean_non_fall_prob = float(1.0 - mean_fall_prob)
        fall_ratio = sum(w["is_fall"] for w in window_results) / total_windows

        # Check sustained fall probability in the peak event region
        streak_avg_prob = float(np.mean(max_streak_probs)) if max_streak_probs else 0.0

        # RIGOROUS FALL DECISION RULE:
        # Requires at least ~1 sec of consecutive fall frames (e.g. 6 windows) with sustained high probability
        if (
            max_consecutive_falls >= min_consecutive_fall_windows
            and streak_avg_prob >= 0.70
        ) or fall_ratio >= 0.30:
            final_prediction = "FALL DETECTED"
            overall_confidence = streak_avg_prob
        else:
            final_prediction = "NON-FALL"
            overall_confidence = mean_non_fall_prob

        return {
            "file_name": h5_path.name,
            "total_frames": num_packets,
            "total_windows": total_windows,
            "final_prediction": final_prediction,
            "overall_confidence": overall_confidence,
            "fall_prob": mean_fall_prob,
            "non_fall_prob": mean_non_fall_prob,
            "window_results": window_results,
        }