"""Offline sampling of the supplied SO-101 jaw meshes. Run as a module from the checkout."""

from pathlib import Path

import numpy as np

from scripts.lift_reset_path import jaws


def support(points):
    # Keep extreme points for the tip silhouette from any viewing direction.
    i = np.arange(600)
    z = 1 - 2 * (i + 0.5) / len(i)
    radius = np.sqrt(1 - z * z)
    phi = np.pi * (1 + np.sqrt(5)) * i
    directions = np.array([radius * np.cos(phi), radius * np.sin(phi), z])
    return points[np.unique(np.einsum("ni,ij->nj", points, directions).argmax(0))]


if __name__ == "__main__":
    fixed, moving, pivot, axis, limits = jaws()
    np.savez_compressed(
        Path(__file__).with_name("jaw_outline.npz"),
        fixed=support(fixed[fixed[:, 2] < -45]),
        moving=support(moving[moving[:, 1] < -22]),
        pivot=pivot,
        axis=axis,
        limits=limits,
    )
