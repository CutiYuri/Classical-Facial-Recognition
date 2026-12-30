"""Image compression with the singular value decomposition (SVD).

Each colour channel of an image is a matrix that factors as U * S * Vt. Keeping
only the k largest singular values gives the best possible rank-k approximation
of that channel, and needs k * (height + width + 1) numbers instead of
height * width.

Running this script writes three files to the output folder:
    compression_comparison.png  the image rebuilt at several ranks
    storage_vs_error.png        storage cost and reconstruction error by rank
    svd_compression.gif         the image losing, then regaining, its detail

Usage:
    python image_compression.py
    python image_compression.py --image photo.png --ranks 5 20 80
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_IMAGE = HERE / "assets" / "Bella1.png"
DEFAULT_OUTPUT = HERE / "results"
DEFAULT_RANKS = [2, 5, 10, 20, 50, 100]


class SVDImage:
    """An RGB image stored as one SVD per colour channel."""

    def __init__(self, pixels):
        self.pixels = np.asarray(pixels, dtype=float)
        self.height, self.width, self.channels = self.pixels.shape
        # NumPy decomposes the last two axes, so move the channels to the front.
        self.U, self.S, self.Vt = np.linalg.svd(
            self.pixels.transpose(2, 0, 1), full_matrices=False
        )

    @property
    def max_rank(self):
        return self.S.shape[1]

    def reconstruct(self, rank):
        """Rebuild the image from its `rank` largest singular values.

        A fractional rank fades the last component in, so 4.5 is halfway
        between rank 4 and rank 5. The GIF uses this to move smoothly.
        """
        weights = np.clip(rank - np.arange(self.max_rank), 0, 1)
        kept = int(np.ceil(min(rank, self.max_rank)))
        scaled_U = self.U[:, :, :kept] * (self.S * weights)[:, None, :kept]
        channels = scaled_U @ self.Vt[:, :kept]
        return np.clip(np.rint(channels), 0, 255).astype(np.uint8).transpose(1, 2, 0)

    def storage_ratio(self, rank):
        """Numbers stored at this rank, relative to the raw pixel count."""
        return rank * (self.height + self.width + 1) / (self.height * self.width)

    def relative_error(self, rank):
        """Share of the image (Frobenius norm) lost by truncating to `rank`."""
        return np.sqrt(np.sum(self.S[:, rank:] ** 2) / np.sum(self.S**2))


def plot_comparison(image, ranks, path):
    """Show the original next to its reconstruction at each rank."""
    panels = [("Original", image.pixels.astype(np.uint8))]
    panels += [
        (f"Rank {k} ({image.storage_ratio(k):.0%} storage)", image.reconstruct(k))
        for k in ranks
    ]
    columns = min(4, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 3.1 * rows), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, pixels) in zip(axes.flat, panels):
        ax.imshow(pixels)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_storage_vs_error(image, path):
    """Plot how storage grows and error shrinks as the rank increases."""
    ranks = np.arange(1, image.max_rank + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ranks, [100 * image.storage_ratio(k) for k in ranks], label="Storage")
    ax.plot(ranks, [100 * image.relative_error(k) for k in ranks], label="Error")
    ax.axhline(100, color="grey", linestyle="--", linewidth=1, label="Raw image size")
    ax.set_xlabel("Singular values kept per channel")
    ax.set_ylabel("% of original")
    ax.set_title("Storage cost and reconstruction error")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_gif(image, path, min_rank=2, blur_frames=30, sharpen_frames=60,
             width=480, frame_ms=60, hold_ms=1000):
    """Animate the image from clear to blurry, then slowly back to clear."""
    # Geometric spacing, because each singular value matters less than the last.
    blur = np.geomspace(image.max_rank, min_rank, blur_frames)
    sharpen = np.geomspace(min_rank, image.max_rank, sharpen_frames)[1:]
    ranks = np.concatenate([blur, sharpen])

    size = (width, round(image.height * width / image.width))
    frames = [
        Image.fromarray(image.reconstruct(k)).resize(size, Image.Resampling.LANCZOS)
        for k in ranks
    ]

    # One palette for every frame, sampled across the blur, prevents flicker.
    samples = frames[:blur_frames:6] + [frames[blur_frames - 1]]
    sheet = Image.new("RGB", (size[0], size[1] * len(samples)))
    for i, sample in enumerate(samples):
        sheet.paste(sample, (0, i * size[1]))
    palette = sheet.quantize(colors=256)
    frames = [frame.quantize(palette=palette) for frame in frames]

    durations = [frame_ms] * len(frames)
    durations[0] = hold_ms
    durations[blur_frames - 1] = hold_ms // 2
    frames[0].save(
        path, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=False,
    )


def main():
    parser = argparse.ArgumentParser(description="Compress an image with the SVD.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ranks", type=int, nargs="+", default=DEFAULT_RANKS)
    args = parser.parse_args()

    image = SVDImage(Image.open(args.image).convert("RGB"))
    if not all(1 <= k <= image.max_rank for k in args.ranks):
        parser.error(f"ranks must be between 1 and {image.max_rank}")

    print(f"{args.image.name}: {image.width}x{image.height}, max rank {image.max_rank}")
    print(f"{'Rank':>6}{'Storage':>10}{'Error':>9}")
    for k in args.ranks:
        print(f"{k:>6}{image.storage_ratio(k):>10.1%}{image.relative_error(k):>9.1%}")

    args.output.mkdir(parents=True, exist_ok=True)
    plot_comparison(image, args.ranks, args.output / "compression_comparison.png")
    plot_storage_vs_error(image, args.output / "storage_vs_error.png")
    make_gif(image, args.output / "svd_compression.gif")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
