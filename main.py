import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split

from datasets.csi_dataset import H5CSIDataset
from models.ted_bilstm_transformer import TedNetBiLSTMTransformer
from preprocessing import (
    amplitude_to_decibels,
    apply_median_filter,
    find_recording,
    load_csi_amplitudes,
    select_subcarrier_trace,
)
from training.trainer import run_training
from visualization import plot_filter_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TED-Net CSI Hybrid Fall Detection Pipeline"
    )

    # Subcommand/Mode switch
    parser.add_argument(
        "--mode",
        type=str,
        choices=["preview", "train"],
        default="train",
        help="Execution mode: 'preview' (plot filter) or 'train' (train hybrid model)",
    )

    # Dataset arguments
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("FallDetection_DATA"),
        help="Dataset directory containing .h5 files",
    )
    parser.add_argument(
        "--file", type=Path, help="Specific HDF5 recording for preview mode"
    )
    parser.add_argument(
        "--output-image",
        type=Path,
        default=Path("median_filter_preview.png"),
        help="Output chart path for preview mode (default: median_filter_preview.png)",
    )
    parser.add_argument(
        "--filter-window",
        type=int,
        default=5,
        help="Median filter window size (default: 5)",
    )
    parser.add_argument(
        "--subcarrier",
        type=int,
        default=0,
        help="Subcarrier index for preview plotting",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=30,
        help="Number of CSI temporal frames per window tensor (default: 30)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=5,
        help="Sliding window stride step size (default: 5)",
    )

    # Training arguments
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of training epochs (default: 50)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for model training (default: 32)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Learning rate for AdamW (default: 1e-4)"
    )
    parser.add_argument(
        "--weight-decay", type=float, default=1e-2, help="L2 weight decay penalty (default: 1e-2)"
    )
    parser.add_argument(
        "--classes",
        type=int,
        default=4,
        help="Number of target action classes (default: 4 [Stand, Walk, Squat, Fall])",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to save the best model checkpoint",
    )

    args = parser.parse_args()
    if args.filter_window < 1 or args.filter_window % 2 == 0:
        parser.error("--filter-window must be a positive odd integer")
    if args.subcarrier < 0:
        parser.error("--subcarrier must be zero or greater")
    return args


def run_preview_pipeline(args: argparse.Namespace) -> None:
    """Load one recording, apply median filtering, and save a before/after dB comparison plot."""
    source = find_recording(args.input_dir, args.file)
    amplitudes = load_csi_amplitudes(source)
    filtered = apply_median_filter(amplitudes, args.filter_window)

    before_db = amplitude_to_decibels(select_subcarrier_trace(amplitudes, args.subcarrier))
    after_db = amplitude_to_decibels(select_subcarrier_trace(filtered, args.subcarrier))

    output_image = args.output_image.resolve()
    plot_filter_comparison(
        before_db,
        after_db,
        output_image,
        source.name,
        args.subcarrier,
        args.filter_window,
    )
    print(f"Recording: {source}")
    print(f"Chart: {output_image}")


def run_training_pipeline(args: argparse.Namespace) -> None:
    """Locate all .h5 files, load windowed dataset, and train TedNetBiLSTMTransformer model."""
    h5_files = sorted(list(args.input_dir.glob("**/*.h5")))
    if not h5_files:
        raise FileNotFoundError(
            f"No .h5 files found under directory '{args.input_dir}'"
        )

    print(f"Found {len(h5_files)} .h5 files in '{args.input_dir}'. Processing dataset...")

    # 1. Build HDF5 Dataset
    full_dataset = H5CSIDataset(
        h5_files=h5_files,
        window_size=args.window_size,
        stride=args.stride,
        apply_filter=True,
        filter_window=args.filter_window,
    )

    # Automatically infer input channels (e.g., 1 for single-stream 500-subcarrier data)
    sample_tensor, _ = full_dataset[0]
    in_channels = sample_tensor.shape[0]

    # 2. Train/Validation Split (80% Train, 20% Val)
    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False
    )

    print(
        f"Dataset loaded: {len(full_dataset)} windowed samples ({train_size} train, {val_size} val)."
    )
    print(f"Detected tensor shape: {sample_tensor.shape} (in_channels={in_channels})")

    # 3. Model Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TedNetBiLSTMTransformer(
        in_channels=in_channels,  # Set dynamically from dataset shape
        cnn_feature_dim=384,
        lstm_hidden_dim=192,
        num_lstm_layers=2,
        nhead=8,
        num_transformer_layers=2,
        num_classes=args.classes,
        dropout=0.3,
    )

    # 4. Run Training Pipeline
    run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_path=args.save_path,
        device=device,
    )

def main() -> None:
    args = parse_args()
    if args.mode == "preview":
        run_preview_pipeline(args)
    elif args.mode == "train":
        run_training_pipeline(args)


if __name__ == "__main__":
    main()