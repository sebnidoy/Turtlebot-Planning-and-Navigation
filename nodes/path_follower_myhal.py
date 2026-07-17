#!/usr/bin/env python3
"""Trajectory-rollout local controller (MyHal simulation / real-robot variant).

Same trajectory-rollout controller as path_follower.py, adapted for the
MyHal lab map and tracking against shortest_path_myhal.npy. Loads a global
path produced by global_planner.py and follows it in closed loop: at every
control cycle a bank of constant-velocity commands is forward simulated,
scored against the current waypoint, obstacle clearance, heading error, and
rotational effort, and the lowest-cost collision-free command is published
to /cmd_vel.
"""
from __future__ import division, print_function
import os

import numpy as np
import rospy
import tf2_ros

# msgs
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path, OccupancyGrid
from visualization_msgs.msg import Marker
from scipy.ndimage import distance_transform_edt

# ros and se2 conversion utils
import utils
from utils import wrap_to_pi
import math


TRANS_GOAL_TOL = .1  # m, tolerance to consider a goal complete
ROT_GOAL_TOL = .3  # rad, tolerance to consider a goal complete
TRANS_VEL_OPTS = [0, 0.05, 0.25, 0.5, 1.0]  # m/s, matched to global_planner vel_max = 1.0
ROT_VEL_OPTS = np.linspace(-1.0, 1.0, 11)  # rad/s, matched to global_planner rot_vel_max = 1.0
CONTROL_RATE = 5  # Hz, how frequently control signals are sent
CONTROL_HORIZON = 5  # seconds. if this is set too high and INTEGRATION_DT is too low, code will take a long time to run!
INTEGRATION_DT = .025  # s, delta t to propagate trajectories forward by
COLLISION_RADIUS = 0.225  # m, radius from base_link to use for collisions, min of 0.2077 based on dimensions of .281 x .306
ROT_DIST_MULT = .1  # multiplier to change effect of rotational distance in choosing correct control
OBS_DIST_MULT = .1  # multiplier to change the effect of low distance to obstacles on a path
ANG_VEL_COST_MULT = .05  # small penalty to discourage unnecessary spinning
MIN_TRANS_DIST_TO_USE_ROT = TRANS_GOAL_TOL  # m, robot has to be within this distance to use rot distance in cost
CORNER_BLEND_DIST = 0.5  # m, blend toward next waypoint to smooth elbows
PATH_NAME = 'shortest_path_myhal.npy'  # global path saved by global_planner.py, expected next to this file

# hardcoded path used to develop/debug this controller independently of the planner
TEMP_HARDCODE_PATH = [[2, -.5, 0], [2.4, -1, -np.pi/2], [2.45, -3.5, -np.pi/2], [1.5, -4.4, np.pi]]  # some possible collisions


class PathFollower():
    def __init__(self):
        # time full path
        self.path_follow_start_time = rospy.Time.now()

        # use tf2 buffer to access transforms between existing frames in tf tree
        self.tf_buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer)
        rospy.sleep(1.0)  # time to get buffer running

        # constant transforms
        self.map_odom_tf = self.tf_buffer.lookup_transform('map', 'odom', rospy.Time(0), rospy.Duration(2.0)).transform
        print(self.map_odom_tf)

        # subscribers and publishers
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.global_path_pub = rospy.Publisher('~global_path', Path, queue_size=1, latch=True)
        self.local_path_pub = rospy.Publisher('~local_path', Path, queue_size=1)
        self.collision_marker_pub = rospy.Publisher('~collision_marker', Marker, queue_size=1)

        # map
        map = rospy.wait_for_message('/map', OccupancyGrid)
        self.map_np = np.array(map.data).reshape(map.info.height, map.info.width)
        self.map_resolution = round(map.info.resolution, 5)
        self.map_origin = -utils.se2_pose_from_pose(map.info.origin)  # negative because of weird way origin is stored
        print(self.map_origin)
        self.map_nonzero_idxes = np.argwhere(self.map_np)
        print(map)

        # Build a distance map
        obs = (self.map_np != 0)
        self.dist_to_obs_pix = distance_transform_edt(~obs)

        # collisions
        self.collision_radius_pix = COLLISION_RADIUS / self.map_resolution
        self.collision_marker = Marker()
        self.collision_marker.header.frame_id = '/map'
        self.collision_marker.ns = '/collision_radius'
        self.collision_marker.id = 0
        self.collision_marker.type = Marker.CYLINDER
        self.collision_marker.action = Marker.ADD
        self.collision_marker.scale.x = COLLISION_RADIUS * 2
        self.collision_marker.scale.y = COLLISION_RADIUS * 2
        self.collision_marker.scale.z = 1.0
        self.collision_marker.color.g = 1.0
        self.collision_marker.color.a = 0.5

        # transforms
        self.map_baselink_tf = self.tf_buffer.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(2.0))
        self.pose_in_map_np = np.zeros(3)
        self.pos_in_map_pix = np.zeros(2)
        self.update_pose()

        # path variables
        cur_dir = os.path.dirname(os.path.realpath(__file__))

        # switch to TEMP_HARDCODE_PATH below to develop this controller without the planner
        self.path_tuples = np.load(os.path.join(cur_dir, PATH_NAME)).T
        # self.path_tuples = np.array(TEMP_HARDCODE_PATH)

        self.path = utils.se2_pose_list_to_path(self.path_tuples, 'map')
        self.global_path_pub.publish(self.path)

        # goal
        self.cur_goal = np.array(self.path_tuples[0])
        self.cur_path_index = 0

        # trajectory rollout tools
        # self.all_opts is a Nx2 array with all N possible combinations of the t and v vels, scaled by integration dt
        self.all_opts = np.array(np.meshgrid(TRANS_VEL_OPTS, ROT_VEL_OPTS)).T.reshape(-1, 2)

        # if there is a [0, 0] option, remove it
        all_zeros_index = (np.abs(self.all_opts) < [0.001, 0.001]).all(axis=1).nonzero()[0]
        if all_zeros_index.size > 0:
            self.all_opts = np.delete(self.all_opts, all_zeros_index, axis=0)
        self.all_opts_scaled = self.all_opts * INTEGRATION_DT # Same as all_opts but just scaled by dt

        self.num_opts = self.all_opts_scaled.shape[0]
        self.horizon_timesteps = int(np.ceil(CONTROL_HORIZON / INTEGRATION_DT))

        self.rate = rospy.Rate(CONTROL_RATE)

        rospy.on_shutdown(self.stop_robot_on_shutdown)
        self.follow_path()
    
    
    def follow_path(self):
        while not rospy.is_shutdown():
            # timing for debugging...loop time should be less than 1/CONTROL_RATE
            tic = rospy.Time.now()

            self.update_pose()
            self.check_and_update_goal()

            # Stop if we've reached the final goal
            final_goal = np.array(self.path_tuples[-1])
            dist_to_final = np.linalg.norm(self.pose_in_map_np[:2] - final_goal[:2])
            rot_to_final = abs(wrap_to_pi(self.pose_in_map_np[2] - final_goal[2]))
            if dist_to_final < TRANS_GOAL_TOL and rot_to_final < ROT_GOAL_TOL:
                rospy.loginfo("Close enough to final goal (dist=%.3f, rot=%.3f). Stopping.",
                              dist_to_final, rot_to_final)
                self.cmd_pub.publish(Twist())  # zero velocity
                break

            # start trajectory rollout algorithm
            # shape of local_paths is (# horizon timesteps + 1, # options, 3) where 3 is the state (x, y, theta)
            # local_paths[t, opt] = pose of robot at time t if we applied control option opt constantly for t*dt seconds
            local_paths = np.zeros([self.horizon_timesteps + 1, self.num_opts, 3])
            local_paths[0] = np.atleast_2d(self.pose_in_map_np).repeat(self.num_opts, axis=0)

            # Propagate every candidate control option forward over the prediction horizon
            for t in range(1, self.horizon_timesteps + 1):
                for opt in range(self.num_opts):
                    dv, dw = self.all_opts_scaled[opt]

                    x_prev = local_paths[t-1, opt, 0]
                    y_prev = local_paths[t-1, opt, 1]
                    th_prev = local_paths[t-1, opt, 2]

                    x_new = x_prev + dv * math.cos(th_prev)
                    y_new = y_prev + dv * math.sin(th_prev)
                    th_new = th_prev + dw

                    local_paths[t, opt, 0] = x_new
                    local_paths[t, opt, 1] = y_new
                    local_paths[t, opt, 2] = wrap_to_pi(th_new)

            # check all trajectory points for collisions
            # first find the closest collision point in the map to each local path point
            local_paths_pixels = (self.map_origin[:2] + local_paths[:, :, :2]) / self.map_resolution 
            valid_mask = np.ones(self.num_opts, dtype=bool)
            local_paths_lowest_collision_dist = np.ones(self.num_opts) * 50

            # Check the points in local_paths_pixels for collisions using the precomputed distance map
            H, W = self.map_np.shape
            for opt in range(local_paths_pixels.shape[1]):
                xs = local_paths_pixels[:, opt, 0]
                ys = local_paths_pixels[:, opt, 1]

                cs = np.rint(xs).astype(np.int32)
                rs = np.rint(ys).astype(np.int32)

                # out-of-bounds mask
                oob = (rs < 0) | (rs >= H) | (cs < 0) | (cs >= W)
                if np.any(oob):
                    valid_mask[opt] = False # remove trajectory from valid mask
                    local_paths_lowest_collision_dist[opt] = 0.0
                    continue

                dists = self.dist_to_obs_pix[rs, cs]  # vectorized lookup
                local_paths_lowest_collision_dist[opt] = float(np.min(dists))

                if np.any(dists < self.collision_radius_pix):
                    valid_mask[opt] = False # remove trajectory from valid mask

            valid_opts = np.where(valid_mask)[0]

            # calculate final cost and choose best option                   
            if valid_opts.size == 0:  # hardcoded recovery if all options have collision
                control = [-.1, 0]
            else:
                tracking_goal = self.get_tracking_goal()

                # Positional distance to waypoint:
                # use closest approach over the rollout (not just endpoint).
                # This prevents "spin-in-place" controls from winning when the
                # waypoint is near but the horizon is long.
                traj_xy = local_paths[:, valid_opts, :2]
                dxy = traj_xy - tracking_goal[:2]
                dist_to_goal = np.min(np.linalg.norm(dxy, axis=2), axis=0)
                
                # angular distance from offset (only applied if we're close enough)
                end_th = local_paths[-1, valid_opts, 2]
                goal_th = tracking_goal[2]
                rot_err = np.abs(np.array([wrap_to_pi(th - goal_th) for th in end_th]))

                rot_cost = np.zeros_like(dist_to_goal)
                use_rot = dist_to_goal < MIN_TRANS_DIST_TO_USE_ROT
                rot_cost[use_rot] = ROT_DIST_MULT * rot_err[use_rot]

                # Closest obstacle distance from trajectory
                obs_dist = local_paths_lowest_collision_dist[valid_opts]
                obs_dist_m = obs_dist * self.map_resolution
                obs_cost = OBS_DIST_MULT / (obs_dist_m + 1e-6)

                spin_cost = ANG_VEL_COST_MULT * np.abs(self.all_opts[valid_opts, 1])
                final_cost = dist_to_goal + obs_cost + rot_cost + spin_cost
                best_opt = valid_opts[np.argmin(final_cost)]
                
                control = self.all_opts[best_opt]
                self.local_path_pub.publish(utils.se2_pose_list_to_path(local_paths[:, best_opt], 'map'))

            # send command to robot
            self.cmd_pub.publish(utils.unicyle_vel_to_twist(control))

            # uncomment out for debugging if necessary
            # print("Selected control: {control}, Loop time: {time}, Max time: {max_time}".format(
            #     control=control, time=(rospy.Time.now() - tic).to_sec(), max_time=1/CONTROL_RATE))

            self.rate.sleep()

    def get_tracking_goal(self):
        # For non-final waypoints, blend toward the next waypoint when close to
        # the current one so elbow transitions are less abrupt.
        tracking_goal = np.array(self.cur_goal, dtype=float)
        is_final_goal = (self.cur_path_index == len(self.path_tuples) - 1)
        if is_final_goal:
            return tracking_goal

        dist_to_cur = np.linalg.norm(self.pose_in_map_np[:2] - tracking_goal[:2])
        if dist_to_cur >= CORNER_BLEND_DIST:
            return tracking_goal

        next_goal = np.array(self.path_tuples[self.cur_path_index + 1], dtype=float)
        alpha = (CORNER_BLEND_DIST - dist_to_cur) / CORNER_BLEND_DIST
        alpha = float(np.clip(alpha, 0.0, 1.0))

        tracking_goal[:2] = (1.0 - alpha) * tracking_goal[:2] + alpha * next_goal[:2]
        next_segment = next_goal[:2] - self.cur_goal[:2]
        if np.linalg.norm(next_segment) > 1e-6:
            tracking_goal[2] = math.atan2(next_segment[1], next_segment[0])

        return tracking_goal

    def update_pose(self):
        # Update numpy poses with current pose using the tf_buffer
        self.map_baselink_tf = self.tf_buffer.lookup_transform('map', 'base_link', rospy.Time(0)).transform
        self.pose_in_map_np[:] = [self.map_baselink_tf.translation.x, self.map_baselink_tf.translation.y,
                                  utils.euler_from_ros_quat(self.map_baselink_tf.rotation)[2]]
        self.pos_in_map_pix = (self.map_origin[:2] + self.pose_in_map_np[:2]) / self.map_resolution
        self.collision_marker.header.stamp = rospy.Time.now()
        self.collision_marker.pose = utils.pose_from_se2_pose(self.pose_in_map_np)
        self.collision_marker_pub.publish(self.collision_marker)

    def check_and_update_goal(self):
        # iterate the goal if necessary
        dist_from_goal = np.linalg.norm(self.pose_in_map_np[:2] - self.cur_goal[:2])
        rot_dist_from_goal = abs(wrap_to_pi(self.pose_in_map_np[2] - self.cur_goal[2]))
        
        is_final_goal = (self.cur_path_index == len(self.path_tuples) - 1)
        passed_waypoint = False
        if self.cur_path_index > 0:
            prev_goal = np.array(self.path_tuples[self.cur_path_index - 1][:2], dtype=float)
            segment = self.cur_goal[:2] - prev_goal
            seg_len_sq = float(np.dot(segment, segment))
            if seg_len_sq > 1e-8:
                rel = self.pose_in_map_np[:2] - self.cur_goal[:2]
                passed_waypoint = float(np.dot(rel, segment)) > 0.0

        # Only enforce heading tolerance at the final waypoint; intermediate waypoints
        # may have inconsistent thetas from RRT* rewiring 
        rot_ok = rot_dist_from_goal < ROT_GOAL_TOL if is_final_goal else True
        waypoint_reached = dist_from_goal < TRANS_GOAL_TOL
        should_advance = (waypoint_reached and rot_ok) if is_final_goal else (waypoint_reached or passed_waypoint)
        if should_advance:
            rospy.loginfo("Goal {goal} at {pose} complete.".format(
                    goal=self.cur_path_index, pose=self.cur_goal))
            if self.cur_path_index == len(self.path_tuples) - 1:
                rospy.loginfo("Full path complete in {time}s! Path Follower node shutting down.".format(
                    time=(rospy.Time.now() - self.path_follow_start_time).to_sec()))
                rospy.signal_shutdown("Full path complete! Path Follower node shutting down.")
            else:
                self.cur_path_index += 1
                self.cur_goal = np.array(self.path_tuples[self.cur_path_index])
        else:
            rospy.logdebug("Goal {goal} at {pose}, trans error: {t_err}, rot error: {r_err}.".format(
                goal=self.cur_path_index, pose=self.cur_goal, t_err=dist_from_goal, r_err=rot_dist_from_goal
            ))

    def stop_robot_on_shutdown(self):
        self.cmd_pub.publish(Twist())
        rospy.loginfo("Published zero vel on shutdown.")


if __name__ == '__main__':
    try:
        rospy.init_node('path_follower', log_level=rospy.DEBUG)
        pf = PathFollower()
    except rospy.ROSInterruptException:
        pass
