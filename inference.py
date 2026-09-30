import argparse
from pathlib import Path

from inference.fall_detector import FallDetector
from inference.formatter import print_inference_summary


def main():
    parser = argparse.ArgumentParser(
        description="WiFi CSI Binary Fall Detector (Fall vs Non-Fall)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--file",
        type=Path,
        required=True,
        help="Path to .h5 CSI recording file",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=30,
        help="Window size used during training",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print window-by-window detailed predictions",
    )

    args = parser.parse_args()

    detector = FallDetector(checkpoint_path=args.checkpoint)
    results = detector.predict_file(args.file, window_size=args.window_size)
    print_inference_summary(results, verbose=args.verbose)


if __name__ == "__main__":
    main()