"""Command-line image generation."""
import argparse
import os
from pathlib import Path

from .inference import generate


def main():
    """Run a single image generation from command-line arguments."""
    parser = argparse.ArgumentParser(description="Generate a 4096 × 4096 image with NVA.")
    parser.add_argument("--model", required=True, choices=("flux-dev",))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    image = generate(args.prompt, model=args.model, weights=args.weights, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output, format="PNG")
