"""Kitchen layout per asset set, chosen by $KITCHEN_ASSETS (replicacad | partnet;
default replicacad). run.sh sets it with --assets. Everything else about the
furniture (joints, handles, AABBs) comes from the models' manifest.json files.

Model poses must match the world files: worlds/kitchen*.sdf (replicacad) and
worlds/kitchen_partnet*.sdf (partnet). Values are in metres / radians; model
frames have the front at +x and the floor at z = 0.
"""
import math
import os

PROFILES = {
    "replicacad": dict(
        poses={"fridge": (-1.5, 2.65, -math.pi / 2), "kitchen_counter": (-2.49, 0.0, 0.0),
               "table_01": (1.5, -0.5, 0.0)},
        door2="bottom_door_hinge",                  # second fridge door (rest checks only)
        # top compartment, fridge model frame: between the side walls, behind the closed
        # door, above the shelf at 1.20 and below the one at 1.56
        fridge_inside=((-0.30, 0.32), (-0.32, 0.33), (1.15, 1.55)),
        cup_fridge=(-1.5, 2.5, 1.2019),             # cup bottom on the fridge shelf (world)
        handle_z=1.15,                              # fridge handle grasp height (world z)
        handle_band=(1.10, 1.20),                   # allowed TCP z at the handle (smoke test)
        handle_bearing=math.radians(45),            # handle/bar off the arm's forward axis (skills)
        drawer_bearing=math.radians(45),
        drawer_release_back=0.10,                   # drawer_pull skill: TCP retreat before arm home
        episode=dict(                               # scripts/kitchen_episodes.py
            v_drive=0.6,                            # base peak speed of the drives [m/s]
            # whole-body door swing to door_goal in swing_dur; base offset at the end
            # (clear of the counter)
            door_goal=math.radians(64.0), swing_dur=7.0, swing_shift=(0.15, 0.0),
            # cup side grasp (hand horizontal, x down; target 45 deg left of the arm's
            # forward axis, hand yawed 20 deg right of the base heading)
            cup_yaw=math.radians(90.0), cup_bearing=math.radians(45), cup_d=0.73,
            cup_delta=math.radians(-20.0), cup_roll=-1, cup_grasp_z=0.084,
            cup_stage=(0.15, -0.20),                # arm to the pre-grasp pose here first
            back_off=(0.25, -0.45),                 # base move after the cup is out
            place_xy=(0.895, -0.75), table_yaw=0.0, table_d=0.70,
            drawer_back=0.3,                        # base back-off before arm home
        ),
    ),
    "partnet": dict(
        # fridge 11211 against the north wall facing south: hinge on its east side, so the
        # door swings east into the open floor; cabinet 46452 against the west wall facing
        # east, drawer bar at the ReplicaCAD drawer's y (0.29).
        poses={"fridge": (-1.5, 2.68, -math.pi / 2), "kitchen_counter": (-2.625, 0.29, 0.0),
               "table_01": (1.5, -0.5, 0.0)},
        door2=None,
        # cavity above the upper wire rack (top 1.1745) up to the ceiling (1.591)
        fridge_inside=((-0.284, 0.258), (-0.267, 0.275), (1.13, 1.59)),
        cup_fridge=(-1.5, 2.56, 1.1765),            # fridge model (0.12, 0, 1.1765)
        # bar is clear of its standoffs between z 0.938 and 1.112 (fingers ~2 cm wide)
        handle_z=1.08,
        handle_band=(0.95, 1.10),
        # handle on the door's west edge: reach it from the west (mirror of replicacad)
        handle_bearing=math.radians(-45),
        drawer_bearing=math.radians(45),
        # 10 cm: the joint move home brushed the drawer front (14.8 -> 13.4 cm)
        drawer_release_back=0.20,
        episode=dict(
            v_drive=0.8,                            # longer drives than replicacad (90 s budget)
            # door to 95 deg: at 64 its edge leaves < 1 cm for the forearm at the cup
            door_goal=math.radians(95.0), swing_dur=8.0, swing_shift=(0.0, 0.0),
            # the open door blocks the east side: reach the cup from the west (mirror);
            # hand x up (link7 above the hand, clear of the rack's front lip)
            cup_yaw=math.radians(100.0), cup_bearing=math.radians(-45), cup_d=0.73,
            cup_delta=math.radians(20.0), cup_roll=1, cup_grasp_z=0.084,
            cup_stage=(-0.15, -0.20),
            back_off=(-0.25, -0.45),
            place_xy=(0.895, -0.30), table_yaw=0.0, table_d=0.70,
            drawer_back=0.3,
        ),
    ),
}

NAME = os.environ.get("KITCHEN_ASSETS", "replicacad")
if NAME not in PROFILES:
    raise ValueError(f"KITCHEN_ASSETS={NAME!r}: expected one of {sorted(PROFILES)}")
PROFILE = PROFILES[NAME]
POSES = PROFILE["poses"]
DOOR2 = PROFILE["door2"]
FRIDGE_INSIDE = PROFILE["fridge_inside"]
CUP_FRIDGE = PROFILE["cup_fridge"]
HANDLE_Z = PROFILE["handle_z"]
HANDLE_BAND = PROFILE["handle_band"]
HANDLE_BEARING = PROFILE["handle_bearing"]
DRAWER_BEARING = PROFILE["drawer_bearing"]
DRAWER_RELEASE_BACK = PROFILE["drawer_release_back"]
EPISODE = PROFILE["episode"]
