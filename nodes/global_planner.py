#!/usr/bin/env python3
"""Sampling-based global planner (RRT / RRT*) for a non-holonomic ground robot.

Builds a tree of collision-free, kinematically-feasible (x, y, theta) poses
over a 2D occupancy-grid map and extracts a path from the start pose to a
goal region. Run directly to plan a path and cache it to disk (as a .npy
file) for the trajectory-rollout local controller to follow.
"""
# Standard Libraries
import numpy as np
import yaml
import pygame
import time
import math
import pygame_utils
from pygame_utils import COLORS
import matplotlib.image as mpimg
from skimage.draw import disk
from skimage.morphology import binary_dilation, disk as sk_disk
import random


def load_map(filename):
    im = mpimg.imread("../maps/" + filename)
    if len(im.shape) > 2:
        im = im[:, :, 0]
    im_np = np.array(im)  # Whitespace is true, black is false
    return im_np


def load_map_yaml(filename):
    with open("../maps/" + filename, "r") as stream:
        map_settings_dict = yaml.safe_load(stream)
    return map_settings_dict


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Node:
    """A single vertex in the planning tree."""
    def __init__(self, point, parent_id, cost):
        self.point = point  # A 3 by 1 vector [x, y, theta]
        self.parent_id = parent_id  # Parent node id (RRT trees have a single parent per node)
        self.cost = cost  # Cost to come to this node
        self.children_ids = []  # Ids of nodes that branch off of this node
        return


class PathPlanner:
    """Sampling-based path planner supporting both RRT and RRT* over an occupancy grid."""
    def __init__(self, map_filename, map_setings_filename, goal_point, stopping_dist):
        # Get map information
        self.occupancy_map = load_map(map_filename)
        self.map_shape = self.occupancy_map.shape
        self.map_settings_dict = load_map_yaml(map_setings_filename)
        self.sample_bounds = np.array([
            [0, 46],
            [-46, 10]
        ])

        # Exclusion zones: rectangular regions to suppress sampling in
        # Each entry is [x_min, x_max, y_min, y_max] in metric coordinates
        self.exclusion_zones = [
            [0, 35, -48, -40],  # bottom open portion
        ]
        self.exclusion_mask = self._build_exclusion_mask()  # (H, W) bool, True = excluded

        self.free_indices = self.get_free_indices()  # free cell indices in occupancy map
        # Get the metric bounds of the map ([[x_min, x_max], [y_min, y_max]])
        self.bounds = np.zeros([2, 2])  # m
        self.bounds[0, 0] = self.map_settings_dict["origin"][0]
        self.bounds[1, 0] = self.map_settings_dict["origin"][1]
        self.bounds[0, 1] = self.map_settings_dict["origin"][0] + self.map_shape[1] * self.map_settings_dict["resolution"]
        self.bounds[1, 1] = self.map_settings_dict["origin"][1] + self.map_shape[0] * self.map_settings_dict["resolution"]
        # Robot information
        self.robot_radius = 0.22  # m
        self.vel_max = 1.0  # m/s -- doubles reach per step for faster tree expansion
        self.rot_vel_max = 1.0  # rad/s -- allows ~57 deg turn per step, important for tight doorways
        # Goal Parameters
        self.goal_point = goal_point  # m
        self.stopping_dist = stopping_dist  # m
        # Trajectory Simulation Parameters
        self.timestep = 1.0  # s
        self.num_substeps = 10
        # Planning storage
        self.nodes = [Node(np.zeros((3, 1)), -1, 0)]
        self.node_grid = np.full(self.map_shape, False)  # keep track of which grid cells are already occupied by nodes
        self.initialize_node_grid()

        # Make an inflated map for bridge sampling
        self.make_inflated_grid()

        # Sampling params
        self.goal_sample_rate = 0.1  # 10% of the time sample the goal directly
        self.bridge_sample_rate = 0.4  # 40% of the time use bridge sampling
        self.bridge_sigma_m = 3.0  # gaussian spread in meters
        self.bridge_trials = 40  # number of attempts before fallback
        # RRT* Specific Parameters
        self.lebesgue_free = np.sum(self.occupancy_map) * self.map_settings_dict["resolution"] ** 2
        self.zeta_d = np.pi
        self.gamma_RRT_star = 2 * (1 + 1/2) ** (1/2) * (self.lebesgue_free / self.zeta_d) ** (1/2)
        self.gamma_RRT = self.gamma_RRT_star + .1
        self.epsilon = 2.5

        # Pygame window for visualization
        self.window = pygame_utils.PygameWindow(
            "Path Planner", (1000, 1000), self.occupancy_map.shape, self.map_settings_dict, self.goal_point, self.stopping_dist)

    def _build_exclusion_mask(self):
        """Build a (H, W) boolean grid. True = cell is inside an exclusion zone."""
        H, W = self.map_shape
        res = self.map_settings_dict["resolution"]
        origin_x, origin_y, _ = self.map_settings_dict["origin"]
        mask = np.full((H, W), False)

        for (xmin, xmax, ymin, ymax) in self.exclusion_zones:
            col_lo = max(0, int((xmin - origin_x) / res))
            col_hi = min(W - 1, int((xmax - origin_x) / res))
            row_hi = min(H - 1, int((H - 1) - (ymin - origin_y) / res))   # ymin -> large row
            row_lo = max(0, int((H - 1) - (ymax - origin_y) / res))       # ymax -> small row
            mask[row_lo:row_hi + 1, col_lo:col_hi + 1] = True

        return mask

    def _filter_by_exclusion(self, indices):
        """Remove (row, col) pairs that fall inside any exclusion zone.
        indices: (N, 2) array of [row, col] pairs."""
        if len(self.exclusion_zones) == 0 or len(indices) == 0:
            return indices
        keep = ~self.exclusion_mask[indices[:, 0], indices[:, 1]]
        return indices[keep]

    def make_inflated_grid(self):
        res = self.map_settings_dict["resolution"]
        r_px = int(np.ceil(self.robot_radius / res))
        obs = ~self.occupancy_map.astype(bool)
        obs_inflated = binary_dilation(obs, sk_disk(r_px))
        self.obs_inflated = obs_inflated                   # True = obstacle (inflated)
        self.occupancy_map_inflated = ~obs_inflated        # True = free (inflated)

        # Filter inflated free indices by sample_bounds (same logic as get_free_indices)
        all_free_inflated = np.argwhere(self.occupancy_map_inflated)
        if self.sample_bounds is not None:
            origin_x, origin_y, _ = self.map_settings_dict["origin"]
            H, W = self.map_shape
            xmin, xmax = self.sample_bounds[0]
            ymin, ymax = self.sample_bounds[1]
            col_min = int((xmin - origin_x) / res)
            col_max = int((xmax - origin_x) / res)
            row_max = int((H - 1) - (ymin - origin_y) / res)
            row_min = int((H - 1) - (ymax - origin_y) / res)
            row_min = max(0, row_min)
            row_max = min(H - 1, row_max)
            col_min = max(0, col_min)
            col_max = min(W - 1, col_max)
            mask = (
                (all_free_inflated[:, 0] >= row_min) &
                (all_free_inflated[:, 0] <= row_max) &
                (all_free_inflated[:, 1] >= col_min) &
                (all_free_inflated[:, 1] <= col_max)
            )
            self.free_indices_inflated = self._filter_by_exclusion(all_free_inflated[mask])
        else:
            self.free_indices_inflated = self._filter_by_exclusion(all_free_inflated)

    def initialize_node_grid(self):
        origin_point = np.zeros((2, 1))          # (x, y) = (0, 0)
        grid_idx = self.point_to_cell(origin_point).flatten()
        row, col = int(grid_idx[0]), int(grid_idx[1])
        self.node_grid[row, col] = True

    def get_free_indices(self):
        res = self.map_settings_dict["resolution"]
        origin_x, origin_y, _ = self.map_settings_dict["origin"]
        H, W = self.map_shape

        all_free = np.argwhere(self.occupancy_map)
        if self.sample_bounds is None:
            return all_free
        xmin, xmax = self.sample_bounds[0]
        ymin, ymax = self.sample_bounds[1]
        # column indices from x
        col_min = int((xmin - origin_x) / res)
        col_max = int((xmax - origin_x) / res)
        # row indices from y (note the flip)
        row_max = int((H - 1) - (ymin - origin_y) / res)
        row_min = int((H - 1) - (ymax - origin_y) / res)
        # clip to map
        row_min = max(0, row_min)
        row_max = min(H - 1, row_max)
        col_min = max(0, col_min)
        col_max = min(W - 1, col_max)

        mask = (
            (all_free[:, 0] >= row_min) &
            (all_free[:, 0] <= row_max) &
            (all_free[:, 1] >= col_min) &
            (all_free[:, 1] <= col_max)
        )

        filtered = all_free[mask]
        return self._filter_by_exclusion(filtered)

    def sample_map_space(self):
        # Return an [x,y] coordinate to drive the robot towards (metric)

        # --- Goal bias ---
        if random.random() < self.goal_sample_rate:
            return self.goal_point.astype(float).reshape(2, 1)
        # --- Bridge sampling ---
        if random.random() < self.bridge_sample_rate:
            p = self.bridge_sample()
            if p is not None:
                return p

        # --- Uniform free sampling ---
        # Sample from inflated-free points to avoid guaranteed collision samples
        return self.random_free_metric(use_inflated=True)

    def metric_from_cell(self, row, col):
        """(row,col) -> 2x1 metric (x,y)."""
        res = self.map_settings_dict["resolution"]
        origin_x = self.map_settings_dict["origin"][0]
        origin_y = self.map_settings_dict["origin"][1]
        num_rows = self.map_shape[0]
        x = origin_x + (col + 0.5) * res
        y = origin_y + (num_rows - 1 - row + 0.5) * res
        return np.array([[x], [y]], dtype=float)

    def random_free_metric(self, use_inflated=False):
        """Uniform sample from free cells (optionally inflated-free)."""
        if use_inflated and hasattr(self, "free_indices_inflated"):
            fi = self.free_indices_inflated
        else:
            fi = self.free_indices
        idx = random.randint(0, len(fi) - 1)
        row, col = fi[idx]
        return self.metric_from_cell(int(row), int(col))

    def random_obstacle_cell_inflated(self):
        """Return a random (row,col) that is obstacle in the inflated mask, within sample_bounds."""
        if not hasattr(self, '_obs_inflated_bounded'):
            occ = np.argwhere(self.obs_inflated)
            if self.sample_bounds is not None and len(occ) > 0:
                res = self.map_settings_dict["resolution"]
                origin_x, origin_y, _ = self.map_settings_dict["origin"]
                H, W = self.map_shape
                xmin, xmax = self.sample_bounds[0]
                ymin, ymax = self.sample_bounds[1]
                col_min = int((xmin - origin_x) / res)
                col_max = int((xmax - origin_x) / res)
                row_max = int((H - 1) - (ymin - origin_y) / res)
                row_min = int((H - 1) - (ymax - origin_y) / res)
                row_min = max(0, row_min)
                row_max = min(H - 1, row_max)
                col_min = max(0, col_min)
                col_max = min(W - 1, col_max)
                mask = (
                    (occ[:, 0] >= row_min) & (occ[:, 0] <= row_max) &
                    (occ[:, 1] >= col_min) & (occ[:, 1] <= col_max)
                )
                self._obs_inflated_bounded = self._filter_by_exclusion(occ[mask])
            else:
                self._obs_inflated_bounded = self._filter_by_exclusion(occ)
        occ = self._obs_inflated_bounded
        if len(occ) == 0:
            return None
        return occ[random.randint(0, len(occ) - 1)]

    def in_bounds_rc(self, r, c):
        H, W = self.map_shape
        return (0 <= r < H) and (0 <= c < W)

    def bridge_sample(self):
        """
        Bridge test sampling on the inflated obstacle mask.
        Returns 2x1 metric point, or None if it fails.
        """
        res = self.map_settings_dict["resolution"]
        sigma_cells = max(1.0, self.bridge_sigma_m / res)
        for _ in range(self.bridge_trials):
            z1 = self.random_obstacle_cell_inflated()
            if z1 is None:
                return None
            r1, c1 = int(z1[0]), int(z1[1])
            dr = int(round(random.gauss(0.0, sigma_cells)))
            dc = int(round(random.gauss(0.0, sigma_cells)))
            r2, c2 = r1 + dr, c1 + dc
            if not self.in_bounds_rc(r2, c2):
                continue
            # both endpoints must be obstacle (inflated)
            if self.obs_inflated[r2, c2]:
                rm = (r1 + r2) // 2
                cm = (c1 + c2) // 2
                if self.in_bounds_rc(rm, cm) and self.occupancy_map_inflated[rm, cm]:
                    # midpoint is free (inflated-free), good narrow passage candidate
                    # Verify midpoint is within sample_bounds
                    if self.sample_bounds is not None:
                        origin_x, origin_y, _ = self.map_settings_dict["origin"]
                        H = self.map_shape[0]
                        xmin, xmax = self.sample_bounds[0]
                        ymin, ymax = self.sample_bounds[1]
                        col_min = int((xmin - origin_x) / res)
                        col_max = int((xmax - origin_x) / res)
                        row_max_b = int((H - 1) - (ymin - origin_y) / res)
                        row_min_b = int((H - 1) - (ymax - origin_y) / res)
                        if not (row_min_b <= rm <= row_max_b and col_min <= cm <= col_max):
                            continue
                    # Reject midpoints inside exclusion zones
                    if self.exclusion_mask[rm, cm]:
                        continue
                    return self.metric_from_cell(rm, cm)
        return None

    def check_if_duplicate(self, point):
        # Check if point is a duplicate of an already existing node
        grid_idx = self.point_to_cell(point).flatten()
        return self.node_grid[grid_idx[0], grid_idx[1]]

    def closest_node(self, point):
        # Returns the index of the closest node
        px, py = point.flatten()
        node_xy = np.array([[n.point[0, 0], n.point[1, 0]] for n in self.nodes])

        # Compute squared distances (avoid sqrt for speed)
        dx = node_xy[:, 0] - px
        dy = node_xy[:, 1] - py
        d2 = dx * dx + dy * dy
        # Index of minimum distance
        return int(np.argmin(d2))

    def simulate_trajectory(self, node_i, point_s):
        # Simulate the non-holonomic motion of the robot, driving from node_i towards point_s.
        # node_i is a 3 by 1 vector [x;y;theta], used to construct the SE(2) transform T_{world<-robot}
        # point_s is the sampled point vector [x; y]

        # Form SE(2) matrix for T_{world-robot}
        x_i, y_i, theta_i = node_i.flatten()
        C_iv = [[math.cos(theta_i), -math.sin(theta_i)], 
                [math.sin(theta_i), math.cos(theta_i)]
        ]
        T_iv = np.eye(3)
        T_iv[:2, :2] = C_iv
        T_iv[0, 2] = x_i
        T_iv[1, 2] = y_i

        # Get trajectory
        vel, rot_vel = self.robot_controller(node_i, point_s)
        relative_robot_traj = self.trajectory_rollout(vel, rot_vel)

        x_world = []
        y_world = []
        theta_world = []
        for i in range(relative_robot_traj.shape[1]):
            x = relative_robot_traj[0, i]
            y = relative_robot_traj[1, i]
            theta = relative_robot_traj[2, i]

            p_v = np.array([x, y, 1])  # point in robot frame
            p_i = T_iv @ p_v  # transformed point in world frame

            x_world.append(p_i[0])
            y_world.append(p_i[1])
            theta_world.append(wrap_to_pi(theta + theta_i))

        robot_traj = np.vstack([x_world, y_world, theta_world])
        return vel, robot_traj

    def robot_controller(self, node_i, point_s):
        # Proportional controller that determines the velocities which nominally move the
        # robot from node_i towards point_s. Max velocities are enforced.
        # node_i is a 3 by 1 vector [x;y;theta]
        # point_s is a 2x1 numpy vector
        x_i, y_i, theta_i = node_i.flatten()
        x_s, y_s = point_s.flatten()

        # Compute errors
        dx = x_s - x_i
        dy = y_s - y_i
        d = math.hypot(dx, dy)

        theta_des = math.atan2(dy, dx)
        e_theta = wrap_to_pi(theta_des - theta_i)

        # Proportional control constants
        k_w = 1.5
        k_v = 0.8
        v_min = 0.0  # allow pure rotation when misaligned, so the robot doesn't drift forward into walls while turning
        w_cmd = k_w * e_theta
        w_cmd = max(-self.rot_vel_max, min(self.rot_vel_max, w_cmd))
        # forward speed scaled by alignment; 1 when e_theta=0, 0 when |e_theta|=90deg
        align = max(0.0, math.cos(e_theta))
        v_cmd = k_v * d * align
        v_cmd = max(v_min, min(self.vel_max, v_cmd))
        return v_cmd, w_cmd

    def trajectory_rollout(self, vel, rot_vel):
        # Given the chosen velocities, compute the trajectory of the robot over the timestep.
        # The returned trajectory is a series of points used for collision checking, expressed
        # relative to the robot's local frame (x, y, theta) = (0, 0, 0), assuming constant
        # linear and angular velocity.
        trajectory = np.zeros((3, self.num_substeps))
        if abs(rot_vel) < 1e-6:
            x_traj = [vel * (i + 1) * self.timestep / self.num_substeps for i in range(self.num_substeps)]
            trajectory[0, :] = x_traj
            return trajectory            

        R = vel / rot_vel
        for i in range(self.num_substeps):
            delta_t = (i + 1) * self.timestep / self.num_substeps
            x = R * math.sin(rot_vel * delta_t)
            y = R * (1 - math.cos(rot_vel * delta_t))
            theta = rot_vel * delta_t

            trajectory[0, i] = x
            trajectory[1, i] = y
            trajectory[2, i] = theta          

        return trajectory

    def point_to_cell(self, points):
        # Convert a series of [x,y] points in the map to the indices for the corresponding cell in the occupancy map
        # points is a 2 by N matrix of points of interest
        N = points.shape[1]
        indices = np.zeros(points.shape, dtype=int)

        for i in range(N):
            x = points[0, i]
            y = points[1, i]
            res = self.map_settings_dict["resolution"]
            origin_x = self.map_settings_dict["origin"][0]
            origin_y = self.map_settings_dict["origin"][1]
            num_rows = self.map_shape[0]

            indices[1, i] = int((x - origin_x) / res)
            indices[0, i] = (num_rows - 1) - math.floor((y - origin_y) / res)

        return indices

    def points_to_robot_circle(self, points):
        # Convert a series of [x,y] points (2 x N) to robot map footprints for collision detection,
        # approximating the robot as a disk of radius robot_radius.
        N = points.shape[1]
        px_radius = int(self.robot_radius / self.map_settings_dict["resolution"])
        pixels = self.point_to_cell(points)
        rr_values = []
        cc_values = []

        for i in range(N):
            row = pixels[0, i]
            col = pixels[1, i]

            rr, cc = disk((row, col), px_radius, shape=self.map_shape)
            rr_values.append(rr)
            cc_values.append(cc)

        return rr_values, cc_values

    def collision_check(self, traj_world):
        # traj_world is trajectory in world frame (3 x N)
        # Use points_to_robot_circle for collision check
        trajectory_points = traj_world[:2, :]
        trajectory_rr, trajectory_cc = self.points_to_robot_circle(trajectory_points)

        N = len(trajectory_rr)  # Number of trajectory rollout points
        last_safe = -1  # Keep track of last safe trajectory substep
        for substep in range(N):
            rr_curr = trajectory_rr[substep]
            cc_curr = trajectory_cc[substep]

            # If every robot footprint pixel for the trajectory point is free, it's collision free
            is_collision = False
            for i in range(len(rr_curr)):
                row = rr_curr[i]
                col = cc_curr[i]

                # if a pixel in robot footprint is on occupied cell in map
                if not self.occupancy_map[row][col]: 
                    is_collision = True
                    break

            if is_collision:
                break

            last_safe = substep

        return last_safe, is_collision

    # RRT* specific functions
    def ball_radius(self):
        # Close neighbor distance
        card_V = len(self.nodes)
        return min(self.gamma_RRT * (np.log(card_V) / card_V) ** (1.0 / 2.0), self.epsilon)

    def connect_node_to_point(self, node_i, point_f, max_steps=20, dist_tol=0.3):
        # Find the non-holonomic path that connects node_i to point_f and return the total
        # cost to come to point_f, or inf if no collision-free connection is found.
        # node_i is a node object
        # point_f is a 2D point
        # dist_tol is a distance tolerance for considering the point reached

        pose = node_i.point.copy()  # 3x1
        traj_world = [pose.copy()]  # list of 3x1
        cost = node_i.cost

        # Check if we're already close enough to begin with
        if np.linalg.norm(pose[:2, 0] - point_f.flatten()) < dist_tol:
            return cost + np.linalg.norm(pose[:2, 0] - point_f.flatten())

        for _ in range(max_steps):
            vel, rot_vel = self.robot_controller(pose, point_f)
            rel = self.trajectory_rollout(vel, rot_vel)

            x_i, y_i, th_i = pose[:, 0]
            c, s = math.cos(th_i), math.sin(th_i)
            T = np.array([[c, -s, x_i],
                          [s, c, y_i],
                          [0, 0, 1]])
            for k in range(rel.shape[1]):
                x_r, y_r, th_r = rel[:, k]

                # Increment cost step
                cost += vel * self.timestep / self.num_substeps

                # Transform to world frame
                p_w = T @ np.array([x_r, y_r, 1.0])
                th_w = wrap_to_pi(th_i + th_r)
                traj_world.append(np.array([[p_w[0]], [p_w[1]], [th_w]]))

                # Check if we've reached the point
                if np.linalg.norm(p_w[:2] - point_f.flatten()) < dist_tol:
                    traj_stacked = np.hstack(traj_world)
                    _, is_collision = self.collision_check(traj_stacked)
                    if is_collision:
                        return float("inf")
                    else:
                        return cost + np.linalg.norm(p_w[:2] - point_f.flatten())

            pose = traj_world[-1]

        return float("inf")

    def update_children(self, node_id, delta_cost):
        # Given a node_id with a changed cost, propagate the cost delta to all its descendants
        stack = [node_id]
        while stack:
            parent_id = stack.pop()
            parent = self.nodes[parent_id]
            for child_id in parent.children_ids:
                child = self.nodes[child_id]
                # update child's cost based on parent's current cost
                child.cost += delta_cost
                # continue down the tree
                stack.append(child_id)

    def get_nodes_within_ball(self, point):
        # point is a 2 by 1 point
        px, py = point.flatten()
        r = self.ball_radius()
        node_xy = np.array([[n.point[0, 0], n.point[1, 0]] for n in self.nodes])

        # Compute squared distances (avoid sqrt for speed)
        dx = node_xy[:, 0] - px
        dy = node_xy[:, 1] - py
        d2 = dx * dx + dy * dy

        # Nodes inside the ball
        mask = d2 < r * r
        node_ids = np.where(mask)[0]
        return node_ids

    # Planner Functions
    def rrt_planning(self):
        # Basic RRT over the given map and robot. Kept alongside RRT* for comparison/debugging.
        num_nodes = 1
        goal_found = False
        while not goal_found:

            # Sample map space
            point = self.sample_map_space()
            # Get the closest point
            closest_node_id = self.closest_node(point)
            # Simulate driving the robot towards the closest point
            vel, trajectory_o = self.simulate_trajectory(self.nodes[closest_node_id].point, point)

            # Check for collisions along the rollout
            trajectory_points = trajectory_o[:2, :]
            trajectory_rr, trajectory_cc = self.points_to_robot_circle(trajectory_points)

            N = len(trajectory_rr)  # Number of trajectory rollout points
            last_safe = -1  # Keep track of last safe trajectory substep
            for substep in range(N):
                rr_curr = trajectory_rr[substep]
                cc_curr = trajectory_cc[substep]

                # If every robot footprint pixel for the trajectory point is free, it's collision free
                is_collision = False
                for i in range(len(rr_curr)):
                    row = rr_curr[i]
                    col = cc_curr[i]

                    # if a pixel in robot footprint is on occupied cell in map
                    if not self.occupancy_map[row][col]: 
                        is_collision = True
                        break

                if is_collision:
                    break

                last_safe = substep

            # Only add last collision-free node if it wasn't the first trajectory rollout point or a duplicate
            if last_safe == -1 or self.check_if_duplicate(trajectory_points[:, last_safe].reshape(-1, 1)):
                continue
            else:
                # cost directly from forward velocity
                print(f"Number of Nodes {num_nodes}")
                new_pose = trajectory_o[:, last_safe]
                cost = vel * (last_safe + 1) * self.timestep / self.num_substeps + self.nodes[closest_node_id].cost
                new_node = Node(new_pose.reshape(-1, 1), closest_node_id, cost)
                self.nodes.append(new_node)

                # add latest new node ID to parent nodes children list
                self.nodes[closest_node_id].children_ids.append(len(self.nodes) - 1) 

                # Update node_grid
                node_pixels = self.point_to_cell(new_pose[:2].reshape(-1, 1))
                self.node_grid[node_pixels[0, 0], node_pixels[1, 0]] = True

                # ---------------- Pygame Update --------------------------
                self.window.check_for_close()
                p_parent = self.nodes[closest_node_id].point.flatten()
                p_new = new_node.point.flatten()

                self.window.add_line(p_parent[:2].copy(), p_new[:2].copy(), width=1, color=pygame_utils.COLORS['b'])

                self.window.add_se2_pose(p_new.copy(), length=2, color=pygame_utils.COLORS['k'])

                num_nodes += 1
                # ----------------------------------------------------------

            # Check if goal has been reached
            dist = np.linalg.norm(new_pose[:2] - self.goal_point.flatten())
            print(f"Distance: {dist} m, Stopping Dist: {self.stopping_dist} m")
            if dist < self.stopping_dist:
                print(f"Goal reached!")
                goal_found = True
        return self.nodes

    def rrt_star_planning(self):
        # RRT* over the given map and robot: adds cost-aware parent selection and rewiring on top of RRT.
        num_nodes = 1
        goal_found = False
        while not goal_found:

            # Sample map space
            point = self.sample_map_space()
            # Get the closest point
            closest_node_id = self.closest_node(point)
            # Simulate driving the robot towards the closest point
            vel, trajectory_o = self.simulate_trajectory(self.nodes[closest_node_id].point, point)

            # Check for collisions along the rollout
            last_safe, _ = self.collision_check(trajectory_o)

            # Only add last collision-free node if it wasn't the first trajectory rollout point or a duplicate
            if last_safe == -1 or self.check_if_duplicate(trajectory_o[:2, last_safe].reshape(-1, 1)):
                continue
            else:
                # cost directly from forward velocity
                new_pose = trajectory_o[:, last_safe]
                node_ids = self.get_nodes_within_ball(new_pose[:2].reshape(2, 1))

                # loop through node_ids to store costs, then pick lowest one
                costs = []
                for node_id in node_ids:
                    # Handle when node_id is the closest node (don't need collision check again)
                    if node_id == closest_node_id:
                        cost = vel * (last_safe + 1) * self.timestep / self.num_substeps + self.nodes[closest_node_id].cost
                        costs.append(cost)
                        continue

                    # Need to collision check other potential connections
                    curr_node = self.nodes[node_id]
                    cost = self.connect_node_to_point(curr_node, new_pose[:2])
                    costs.append(cost)

                if len(costs) == 0:
                    smallest_cost = vel * (last_safe + 1) * self.timestep / self.num_substeps + self.nodes[closest_node_id].cost
                    parent_id = closest_node_id
                else:
                    cost_array = np.array(costs)
                    smallest_cost_idx = int(np.argmin(cost_array))
                    parent_id = node_ids[smallest_cost_idx]
                    smallest_cost = costs[smallest_cost_idx]

                # Connect new node to the node in the ball which yields the smallest cost to come
                new_node = Node(new_pose.reshape(-1, 1), parent_id, smallest_cost)
                self.nodes.append(new_node)

                # add latest new node ID to parent nodes children list
                new_node_id = len(self.nodes) - 1
                self.nodes[parent_id].children_ids.append(new_node_id) 

                # Update node_grid
                node_pixels = self.point_to_cell(new_pose[:2].reshape(-1, 1))
                self.node_grid[node_pixels[0, 0], node_pixels[1, 0]] = True

                # Check for rewiring for nodes within ball
                for node_id in node_ids:
                    curr_node = self.nodes[node_id]
                    rewire_cost = self.connect_node_to_point(new_node, curr_node.point[:2])
                    curr_cost = curr_node.cost
                    curr_parent_id = curr_node.parent_id
                    curr_parent = self.nodes[curr_parent_id]
                    if rewire_cost < curr_cost:
                        delta_cost = rewire_cost - curr_cost
                        curr_node.cost = rewire_cost

                        # NOTE: Do NOT update curr_node.point[2,0] (theta) here.
                        # Theta is "don't care" during rewiring -- changing it would
                        # invalidate trajectories already computed from this node
                        # to its children, which update_children does not re-verify.

                        # Tree bookkeeping
                        curr_node.parent_id = new_node_id
                        self.update_children(node_id, delta_cost)

                        if curr_parent_id != -1:
                            self.nodes[curr_parent_id].children_ids.remove(node_id)

                        self.nodes[curr_node.parent_id].children_ids.append(node_id)

                        # Erase line and draw a new one
                        self.window.remove_line(curr_parent.point[:2].flatten().copy(), curr_node.point[:2].flatten().copy())
                        self.window.add_line(new_pose[:2].copy(), curr_node.point[:2].flatten().copy(), width=1, color=pygame_utils.COLORS['b'])

                # ---------------- Pygame Update --------------------------
                self.window.check_for_close()
                p_parent = self.nodes[parent_id].point.flatten()
                p_new = new_node.point.flatten()

                self.window.add_line(p_parent[:2].copy(), p_new[:2].copy(), width=1, color=pygame_utils.COLORS['b'])

                self.window.add_se2_pose(p_new.copy(), length=2, color=pygame_utils.COLORS['k'])

                num_nodes += 1
                # ----------------------------------------------------------

            # Check if goal has been reached
            dist = np.linalg.norm(new_pose[:2] - self.goal_point.flatten())
            if dist < self.stopping_dist:
                print(f"Distance: {dist} m, Stopping Dist: {self.stopping_dist} m")
                print(f"Goal reached!")
                goal_found = True
        return self.nodes

    def recover_path(self, node_id=-1):
        path = [self.nodes[node_id].point]
        current_node_id = self.nodes[node_id].parent_id
        while current_node_id > -1:
            path.append(self.nodes[current_node_id].point)
            current_node_id = self.nodes[current_node_id].parent_id
        path.reverse()
        return path


def main():
    # Set map information
    map_filename = "willowgarageworld_05res.png"
    # map_filename = "myhal.png"

    map_setings_filename = "willowgarageworld_05res.yaml"
    # map_setings_filename = "myhal.yaml"
    
    # robot information
    goal_point = np.array([[42.05], [-44]])  # m
    # goal_point = np.array([[7], [0]])  # m, myhal goal point
    
    stopping_dist = 0.25  # m
    path_planner = PathPlanner(map_filename, map_setings_filename, goal_point, stopping_dist)
    # nodes = path_planner.rrt_planning()

    nodes = path_planner.rrt_star_planning()
    node_path_metric = np.hstack(path_planner.recover_path())
    print("Saving shortest path")
    np.save("shortest_path.npy", node_path_metric)

    while True:
        path_planner.window.check_for_close()
        pygame.time.wait(30)  # 30 ms ~ 33 Hz


if __name__ == '__main__':
    main()
