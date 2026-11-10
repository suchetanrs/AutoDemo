# Goal of one arm. Exactly one of: named (an SRDF state, e.g. "home"), joints (6 values, rad), pose (TCP <arm>_tcp in
# the world frame; used when named is empty and joints is empty).
string arm                      # left | right
string named
float64[] joints
geometry_msgs/Pose pose
bool allow_flip                 # pose goals: the pose turned 180 deg about the approach (TCP z) axis is accepted too
float64 jaw_width               # jaw opening [m] of this arm's fingers in the plan's collision checks; 0 = as measured now
