cmake_minimum_required(VERSION 2.8.3)
project(rob521_lab2)

## Find catkin macros and libraries
find_package(catkin REQUIRED COMPONENTS
  actionlib
  actionlib_msgs
  geometry_msgs
  interactive_markers
  message_generation
  message_runtime
  nav_msgs
  rospy
  sensor_msgs
  std_msgs
  turtlebot3_bringup
  turtlebot3_msgs
  visualization_msgs
)

###################################
## catkin specific configuration ##
###################################
catkin_package()

###########
## Build ##
###########

include_directories(
  ${catkin_INCLUDE_DIRS}
)
