# Turtlebot Planning and Navigation

A complete ROS navigation stack for a **TurtleBot3 Waffle Pi**: a sampling-based
global planner (RRT / RRT\*) that plans a collision-free path over an
occupancy-grid map, paired with a trajectory-rollout local controller that
tracks that path in closed loop while actively avoiding obstacles. The stack
was developed and validated in Gazebo simulation (Willow Garage and MyHal
environments) and deployed on a physical TurtleBot3.

<p align="center">
  <img src="nodes/shortest_path_RRT_overlay.png" width="46%" alt="Basic RRT path">
  <img src="nodes/shortest_path_overlay.png" width="46%" alt="RRT* path">
</p>
<p align="center"><em>Basic RRT (left) vs. RRT* (right) on the same Willow Garage map and goal.
RRT* rewires the tree as it grows, producing a visibly shorter, smoother route.</em></p>

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
  - [Global planning: RRT and RRT\*](#global-planning-rrt-and-rrt)
  - [Local planning: trajectory rollout](#local-planning-trajectory-rollout)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Usage](#usage)
- [Results](#results)
- [Design notes](#design-notes)
- [Possible extensions](#possible-extensions)

## Overview

The robot is modeled as a non-holonomic unicycle with state $\mathbf{x} = [x, y, \theta]^T$
and control input $\mathbf{u} = [v, \omega]^T$ (translational and angular velocity). The
navigation stack is split into two decoupled layers, which is a standard pattern in
mobile robotics:

```
                 occupancy grid + goal
                          |
                          v
      +-------------------------------------+
      |   Global Planner (global_planner.py) |   -- offline / one-shot
      |   RRT or RRT* over the map           |
      +-------------------------------------+
                          |
                 shortest_path*.npy (x, y, theta waypoints)
                          |
                          v
      +-------------------------------------+
      |  Local Controller (path_follower*.py)|   -- online, closed loop @ 5 Hz
      |  Trajectory-rollout / DWA-style       |
      +-------------------------------------+
                          |
                          v
                      /cmd_vel  ->  robot
```

- **Global planner** - runs once, offline, directly against the map image/YAML
  (no ROS master required). It produces a sequence of collision-free
  `(x, y, theta)` waypoints and saves them to a `.npy` file.
- **Local controller** - a ROS node that loads the saved waypoints and drives
  the real (or simulated) robot toward them, replanning velocity commands at
  every control cycle from the robot's actual pose. This closed-loop design is
  what makes the system robust to localization drift and actuation error,
  instead of blindly replaying the planner's original open-loop controls.

## How it works

### Global planning: RRT and RRT\*

Implemented in [`nodes/global_planner.py`](nodes/global_planner.py) (`PathPlanner` class).

**Map representation & collision checking.** The environment is a 2D
occupancy-grid image plus a YAML file with resolution/origin. Metric robot
coordinates are converted to grid cells via `point_to_cell`, and the robot is
approximated as a circular footprint (`points_to_robot_circle`) rather than a
point - for every candidate pose, the disk of cells covered by the robot's
radius is checked against the map. Collision checking runs against every
intermediate point of a trajectory rollout, not just its endpoints, so an edge
can't "tunnel" through a wall between two valid samples.

**Motion model.** Tree edges are generated with a constant-velocity unicycle
model integrated over several substeps (`trajectory_rollout`), with a
proportional controller (`robot_controller`) choosing bounded $(v, \omega)$ that
nominally steers the robot from an existing node toward a sampled point. The
resulting arc is transformed from the robot frame into the world frame and
checked for collisions substep by substep.

**Hybrid sampling.** Instead of pure uniform sampling, `sample_map_space` mixes
three strategies:
- **10% goal bias** - sample the goal directly to encourage convergence.
- **40% bridge sampling** - sample pairs of (inflated) obstacle cells and keep
  the midpoint if it lands in free space; this significantly increases the hit
  rate for narrow passages like doorways and hallways that uniform sampling
  tends to miss.
- **Remaining samples** - uniform over free space.

**RRT.** For every sample: find the closest tree node (`closest_node`), roll out
a feasible arc toward it, collision-check the arc, and append the last
collision-free pose as a new node with a parent pointer. Repeat until the goal
region is reached, then reconstruct the path by walking parent pointers
(`recover_path`).

**RRT\*.** Adds two operations on top of RRT:
- *Cost-aware parent selection* - after generating a candidate node, every
  existing node inside a shrinking neighborhood ball (`get_nodes_within_ball`,
  radius from `ball_radius`) is considered as a potential parent.
  `connect_node_to_point` re-simulates a feasible, collision-checked connection
  to each candidate and returns its cost-to-come; the cheapest candidate wins.
- *Rewiring* - after insertion, the planner checks whether any node in the same
  neighborhood ball would be cheaper to reach through the new node. If so, the
  old parent link is removed, the new parent is assigned, and the cost delta is
  propagated to all descendants (`update_children`).

This iterative improvement is what lets RRT* approach an optimal path as the
node count grows, rather than settling for the first feasible route the way
plain RRT does - visible directly in the [Results](#results) figures.

### Local planning: trajectory rollout

Implemented in [`nodes/path_follower.py`](nodes/path_follower.py) (Willow Garage)
and [`nodes/path_follower_myhal.py`](nodes/path_follower_myhal.py) (MyHal / real
robot).

At every control cycle (5 Hz):

1. **Generate candidates.** A discrete grid of constant-velocity commands is
   built from 5 translational speeds (0 to 0.26–1.0 m/s) and 11 rotational
   speeds (±1.0–1.82 rad/s), for up to 55 candidate commands.
2. **Forward-simulate.** Each candidate is integrated for a 5 s horizon at a
   0.025 s timestep (~200 predicted poses per candidate).
3. **Collision-check.** Every predicted pose is looked up against a
   precomputed Euclidean distance-transform of the occupancy grid
   (`scipy.ndimage.distance_transform_edt`). Any trajectory that comes within
   the robot's collision radius (0.225 m) of an obstacle is discarded, and
   remaining clearance is used as a soft cost as well.
4. **Score and select.** Surviving trajectories are scored by a weighted cost:
   - closest approach to the active waypoint (not just the endpoint, which
     keeps "spin in place" commands from winning near a waypoint),
   - obstacle clearance (inverse-distance penalty),
   - heading error to the waypoint (only once close enough to matter),
   - a small penalty on angular velocity to discourage unnecessary spinning,
   - **corner blending** - inside ~0.5 m of a waypoint, the tracking target is
     interpolated toward the next waypoint so the robot doesn't stop-turn-go at
     every corner.
   The lowest-cost command is published to `/cmd_vel`. This repeats until the
   final waypoint is reached within position/heading tolerance.

## Repository layout

```
├── nodes/
│   ├── global_planner.py            # RRT / RRT* global planner (standalone script)
│   ├── path_follower.py             # trajectory-rollout controller, Willow Garage
│   ├── path_follower_myhal.py       # trajectory-rollout controller, MyHal + real robot
│   ├── utils.py                     # ROS <-> SE(2)/numpy conversion helpers
│   ├── pygame_utils.py              # live pygame visualization for the planner
│   ├── visualize_path_willowgarage.py     # plot a saved RRT* path over the map
│   ├── visualize_path_willowgarage_rrt.py # plot a saved basic-RRT path over the map
│   ├── visualize_path_myhal.py            # plot a saved MyHal path over the map
│   └── *.npy                        # cached planner outputs (generated)
├── maps/                            # occupancy grids + YAML metadata (Willow Garage, MyHal)
├── worlds/                          # Gazebo world files
├── launch/                          # roslaunch files (Gazebo spawn + map/rviz view)
├── rviz/                            # rviz configuration
├── package.xml / CMakeLists.txt     # catkin package definition
└── overview.md                      # extended technical write-up (local reference only)
```

## Setup

Tested against ROS1 (Melodic/Noetic) with a TurtleBot3 workspace
(`turtlebot3`, `turtlebot3_msgs`, `turtlebot3_bringup`) sourced alongside this
package in a catkin workspace.

Python dependencies (Python 3):

```bash
pip install numpy scipy scikit-image pyyaml matplotlib pygame
```

ROS-side Python dependencies (`rospy`, `tf2_ros`, `tf_conversions`, message
packages) come from the ROS distro and `package.xml`.

## Usage

**1. Plan a global path.** The planner is a standalone script (no ROS master
needed) - run it from the `nodes/` directory so its relative map paths resolve:

```bash
cd nodes
python3 global_planner.py
```

A pygame window shows the tree growing live; once the goal region is reached,
the path is saved as `shortest_path.npy` (edit `map_filename` /
`map_setings_filename` / `goal_point` at the bottom of `global_planner.py` to
target the MyHal map instead, and rename the saved file to
`shortest_path_myhal.npy`).

**2. Bring up simulation.**

```bash
roslaunch rob521_lab2 willowgarage_world.launch   # Gazebo, Willow Garage world
roslaunch rob521_lab2 map_view.launch             # map server + rviz
```

(swap for `myhal_map_view_gazebo.launch` / `myhal_map_view.launch` for the
MyHal environment).

**3. Run the local controller.**

```bash
rosrun rob521_lab2 path_follower.py         # Willow Garage
rosrun rob521_lab2 path_follower_myhal.py   # MyHal / real robot
```

**4. Visualize a saved path offline.**

```bash
cd nodes
python3 visualize_path_willowgarage.py
python3 visualize_path_willowgarage_rrt.py
python3 visualize_path_myhal.py
```

## Results

| Willow Garage - basic RRT | Willow Garage - RRT\* |
|---|---|
| ![RRT](nodes/shortest_path_RRT_overlay.png) | ![RRT*](nodes/shortest_path_overlay.png) |

RRT* consistently produces a shorter, more direct route than plain RRT on the
same map and goal, thanks to cost-aware parent selection and rewiring.

![MyHal path](nodes/shortest_path_myhal_overlay.png)

The same pipeline transfers directly to the smaller MyHal lab map (goal near
`[7, 0]`), and the resulting RRT* path plus trajectory-rollout controller were
validated in the MyHal Gazebo simulation and on a physical TurtleBot3,
including an open-loop RRT* run on hardware.

## Design notes

- **Hybrid sampling** - goal bias speeds convergence; bridge sampling
  specifically targets narrow passages that uniform sampling under-samples.
- **Vehicle-aware tree expansion** - edges are generated from unicycle
  kinematics rather than straight lines, so the tree only contains
  dynamically feasible motions.
- **Dense collision checking** - every intermediate rollout pose is checked,
  not just edge endpoints, preventing edges from cutting through obstacles.
- **RRT\* rewiring** - continuously reconsiders parent relationships instead of
  freezing the first feasible route, letting the tree improve as it grows.
- **Closed-loop local control** - velocity commands are replanned every cycle
  from the robot's current estimated pose, which is far more robust to
  localization/actuation error than replaying the planner's original controls
  open-loop.
- **Corner blending** - interpolating the tracking target toward the next
  waypoint near corners removes the stop-turn-go behavior a naive
  waypoint-follower would otherwise show.

## Possible extensions

- Informed sampling (e.g. informed RRT\*) once an initial solution is found, to
  focus further refinement on the region that could plausibly shorten the path.
- Kinodynamic cost-to-go heuristics instead of Euclidean distance for closer
  matches to actual unicycle travel cost.
- Replacing the discrete trajectory-rollout velocity grid with a continuous
  optimization (e.g. MPC) for smoother control.
