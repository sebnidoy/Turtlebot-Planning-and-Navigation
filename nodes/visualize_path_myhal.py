#!/usr/bin/env python3
"""Plot shortest_path_myhal.npy (RRT*) over the MyHal map."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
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
    map_yaml_path = repo_root / "maps" / "myhal.yaml"
    path_file = Path(__file__).resolve().parent / "shortest_path_myhal.npy"
    output_file = Path(__file__).resolve().parent / "shortest_path_myhal_overlay.png"

    # Load map config
    with map_yaml_path.open("r", encoding="utf-8") as yaml_stream:
        map_config = yaml.safe_load(yaml_stream)

    map_resolution = float(map_config["resolution"])
    map_origin_x, map_origin_y = map_config["origin"][:2]

    # Load the map image (try .png first, fall back to .pgm)
    map_png_path = repo_root / "maps" / "myhal.png"
    map_pgm_path = repo_root / "maps" / "myhal.pgm"
    if map_png_path.exists():
        map_image = mpimg.imread(str(map_png_path))
    elif map_pgm_path.exists():
        map_image = mpimg.imread(str(map_pgm_path))
    else:
        raise FileNotFoundError("Could not find myhal.png or myhal.pgm in maps/")

    if map_image.ndim == 3:
        map_image = map_image[:, :, 0]

    map_height, map_width = map_image.shape

    # Metric extent: the image top-left is (origin_x, origin_y + height*res)
    # and bottom-right is (origin_x + width*res, origin_y).
    # Using origin="lower" so y-axis points upward in the plot.
    extent = [
        map_origin_x,
        map_origin_x + map_width * map_resolution,
        map_origin_y,
        map_origin_y + map_height * map_resolution,
    ]

    # Load the planned path
    shortest_path = load_path(path_file)
    x_coords = shortest_path[0, :]
    y_coords = shortest_path[1, :]
    theta = shortest_path[2, :]

    print(f"Map image shape : {map_image.shape} (H x W pixels)")
    print(f"Map resolution  : {map_resolution} m/pixel")
    print(f"Map origin      : ({map_origin_x}, {map_origin_y})")
    print(f"Map extent      : x=[{extent[0]:.2f}, {extent[1]:.2f}], "
          f"y=[{extent[2]:.2f}, {extent[3]:.2f}]")
    print(f"Path waypoints  : {shortest_path.shape[1]}")
    print(f"Path x range    : [{x_coords.min():.2f}, {x_coords.max():.2f}]")
    print(f"Path y range    : [{y_coords.min():.2f}, {y_coords.max():.2f}]")

    # Plot
    fig, axis = plt.subplots(figsize=(14, 5))

    # Flip the image vertically so that origin="lower" displays it correctly.
    # The raw image has row-0 at the top, but in metric coords y increases upward.
    axis.imshow(np.flipud(map_image), cmap="gray", origin="lower", extent=extent)

    # Path
    axis.plot(x_coords, y_coords, color="red", linewidth=2.0,
              label="shortest_path_myhal.npy")

    # Start and goal markers
    axis.scatter(x_coords[0], y_coords[0], color="lime", edgecolors="black",
                 s=80, zorder=5, label="start")
    axis.scatter(x_coords[-1], y_coords[-1], color="cyan", edgecolors="black",
                 s=80, zorder=5, label="goal")

    # Heading arrows at every Nth waypoint
    n_arrows = min(20, len(x_coords))
    step = max(1, len(x_coords) // n_arrows)
    arrow_len = 0.15  # meters
    for i in range(0, len(x_coords), step):
        dx = arrow_len * np.cos(theta[i])
        dy = arrow_len * np.sin(theta[i])
        axis.annotate("", xy=(x_coords[i] + dx, y_coords[i] + dy),
                       xytext=(x_coords[i], y_coords[i]),
                       arrowprops=dict(arrowstyle="->", color="blue", lw=1.2))

    axis.set_title("RRT* Shortest Path on MyHal Map")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_aspect("equal")
    axis.legend(loc="upper right")
    axis.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_file, dpi=200)
    print(f"\nSaved overlay plot to: {output_file}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
