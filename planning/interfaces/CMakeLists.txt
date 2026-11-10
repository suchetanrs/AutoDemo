cmake_minimum_required(VERSION 3.8)
project(planning_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ArmTarget.msg"
  "action/Move.action"
  "action/Gripper.action"
  "srv/ChooseGrasp.srv"
  "srv/LoadScene.srv"
  "srv/AddBox.srv"
  "srv/ObjectOp.srv"
  DEPENDENCIES geometry_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
