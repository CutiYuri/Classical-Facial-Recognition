"""Classical facial recognition with eigenfaces.

Face images are flattened into vectors, centred on the mean face, and factored
with the singular value decomposition (SVD). The leading left singular vectors
are the "eigenfaces". Projecting a face onto them reduces 10,304 pixels to a few
weights, and a new face is identified by its nearest neighbour in that space.

Running this script prints the recognition accuracy and writes two files to the
output folder:
    eigenfaces.png  the leading eigenfaces
    matches.png     sample test faces beside their closest training face

Dataset: the ORL Database of Faces, Olivetti Research Laboratory (40 people, 10
images each). F. Samaria and A. Harter, "Parameterisation of a stochastic model
for human face identification", 1994.

Usage:
    python facial_recognition.py
    python facial_recognition.py --components 50
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "assets"
DEFAULT_OUTPUT = HERE / "results"


def load_faces(data_dir):
    """Load faces stored as s<person>/<number>.pgm.

    Returns an (images, height, width) array and the person ID of each image.
    """
    paths = sorted(
        data_dir.glob("s*/*.pgm"),
        key=lambda path: (int(path.parent.name[1:]), int(path.stem)),
    )
    if not paths:
        raise FileNotFoundError(f"No face images found in {data_dir}")
    faces = np.stack([np.asarray(Image.open(path), dtype=float) for path in paths])
    people = np.array([int(path.parent.name[1:]) for path in paths])
    return faces, people


class EigenfaceRecognizer:
    """Nearest-neighbour face recognition in eigenface space."""

    def __init__(self, components=20):
        self.components = components

    def fit(self, faces, people):
        self.people = people
        A = faces.reshape(len(faces), -1).T  # one face per column
        self.mean_face = A.mean(axis=1, keepdims=True)
        U, S, Vt = np.linalg.svd(A - self.mean_face, full_matrices=False)
        k = self.components
        self.eigenfaces = U[:, :k]
        self.weights = S[:k, None] * Vt[:k]
        self.explained_variance = np.sum(S[:k] ** 2) / np.sum(S**2)
        return self

    def project(self, faces):
        """Return the eigenface weights of each face, one column per face."""
        A = faces.reshape(len(faces), -1).T
        return self.eigenfaces.T @ (A - self.mean_face)

    def match(self, faces):
        """Return the index of the closest training face for each face."""
        differences = self.weights[:, :, None] - self.project(faces)[:, None, :]
        return np.argmin(np.sum(differences**2, axis=0), axis=0)

    def predict(self, faces):
        """Return the predicted person ID for each face."""
        return self.people[self.match(faces)]


def plot_eigenfaces(model, face_shape, path, count=20):
    """Show the leading eigenfaces in a grid."""
    count = min(count, model.eigenfaces.shape[1])
    columns = min(5, count)
    rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(1.8 * columns, 2.3 * rows), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for i, ax in enumerate(axes.flat[:count]):
        ax.imshow(model.eigenfaces[:, i].reshape(face_shape), cmap="gray")
        ax.set_title(f"#{i + 1}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_matches(model, train_faces, test_faces, test_people, path, count=6):
    """Show evenly spaced test faces above their closest training faces."""
    samples = np.linspace(0, len(test_faces) - 1, count, dtype=int)
    matches = model.match(test_faces[samples])
    fig, axes = plt.subplots(2, count, figsize=(1.8 * count, 5))
    for column, (sample, match) in enumerate(zip(samples, matches)):
        actual, predicted = test_people[sample], model.people[match]
        axes[0, column].imshow(test_faces[sample], cmap="gray")
        axes[0, column].set_title(f"Test: person {actual}", fontsize=9)
        axes[1, column].imshow(train_faces[match], cmap="gray")
        axes[1, column].set_title(
            f"Match: person {predicted}", fontsize=9,
            color="green" if predicted == actual else "red",
        )
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Recognise faces with eigenfaces.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--components", type=int, default=20,
                        help="number of eigenfaces to keep (default: 20)")
    args = parser.parse_args()

    faces, people = load_faces(args.data)
    # Alternate images, giving five training and five test images per person.
    train_faces, train_people = faces[::2], people[::2]
    test_faces, test_people = faces[1::2], people[1::2]
    if not 1 <= args.components <= len(train_faces):
        parser.error(f"components must be between 1 and {len(train_faces)}")

    model = EigenfaceRecognizer(args.components).fit(train_faces, train_people)
    correct = np.sum(model.predict(test_faces) == test_people)

    print(f"Training faces: {len(train_faces)}, test faces: {len(test_faces)}")
    print(f"Eigenfaces: {args.components} "
          f"({model.explained_variance:.1%} of variance)")
    print(f"Accuracy: {correct / len(test_faces):.1%} ({correct}/{len(test_faces)})")

    args.output.mkdir(parents=True, exist_ok=True)
    plot_eigenfaces(model, faces.shape[1:], args.output / "eigenfaces.png")
    plot_matches(model, train_faces, test_faces, test_people,
                 args.output / "matches.png")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
