"""Inference engine and output formatting for WiFi CSI fall detection."""

from inference.fall_detector import FallDetector
from inference.formatter import print_inference_summary

__all__ = ["FallDetector", "print_inference_summary"]
