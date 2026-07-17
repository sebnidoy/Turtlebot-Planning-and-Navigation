#!/usr/bin/env python3
"""Plot shortest_path.npy (RRT*) over the Willow Garage map."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


def load_path(path_file: Path) -> np.ndarray:
    path_data = np.load(path_file)
    if path_data.ndim != 2:
        raise ValueError(f"Expected 2D path array, got shape {path_data.shape}")

    # global_planner.py saves paths as shape (3, N): rows are x, y, theta.
    if path_data.shape[0] == 3:
        return path_data
    if path_data.shape[1] == 3:
        return path_data.T

    raise ValueError(
        "Expected path array with 3 rows or 3 columns "
        f"(x, y, theta), got shape {path_data.shape}"
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    map_yaml_path = repo_root / "maps" / "willowgarageworld_05res.yaml"
    path_file = Path(__file__).resolve().parent / "shortest_path.npy"
    output_file = Path(__file__).resolve().parent / "shortest_path_overlay.png"

    with map_yaml_path.open("r", encoding="utf-8") as yaml_stream:
        map_config = yaml.safe_load(yaml_stream)

    map_image_path = map_yaml_path.parent / map_config["image"]
    map_resolution = float(map_config["resolution"])
    map_origin_x, map_origin_y = map_config["origin"][:2]

    map_image = plt.imread(map_image_path)
    if map_image.ndim == 3:
        map_image = map_image[:, :, 0]

    shortest_path = load_path(path_file)
    x_coords = shortest_path[0, :]
    y_coords = shortest_path[1, :]

    map_height, map_width = map_image.shape
    extent = [
        map_origin_x,
        map_origin_x + map_width * map_resolution,
        map_origin_y,
        map_origin_y + map_height * map_resolution,
    ]

    fig, axis = plt.subplots(figsize=(10, 10))
    axis.imshow(map_image, cmap="gray", origin="upper", extent=extent)
    axis.plot(x_coords, y_coords, color="red", linewidth=2.0, label="shortest_path.npy")
    axis.scatter(x_coords[0], y_coords[0], color="lime", s=40, label="start", zorder=5)
    axis.scatter(x_coords[-1], y_coords[-1], color="cyan", s=40, label="goal", zorder=5)

    axis.set_title("RRT* Shortest Path Overlaid on Willow Garage Map")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_aspect("equal")
    axis.legend(loc="upper right")
    axis.grid(False)

    fig.tight_layout()
    fig.savefig(output_file, dpi=200)
    plt.show()
    plt.close(fig)

    print(f"Saved overlay plot to: {output_file}")


if __name__ == "__main__":
    main()
