"""A parallel-jaw gripper read from the rig URDF, in its TCP frame (numpy only).

The PiperX defaults: links <prefix>gripper_base / gripper_link1 / gripper_link2, prismatic `gripper` joint = jaw opening
[m] (the fingers are mimic joints, +-w/2 each), TCP `tcp` between the fingertips: X = jaw opening, Y down, Z = approach
(planning/robot_description/urdf/piper_x/piper_x_follower.xacro). The finger tips are 18 mm past the TCP.

  g = ParallelGripper()
  g.meshes(0.03)        # {link: (V (N,3) in the TCP frame, F (M,3))} with the jaws 30 mm apart
  g.pad                 # finger contact face: z range / z_mid along the approach, (Y, Z) triangles (planning/piperx_kin)
"""
import os

import numpy as np

from planning import piperx_kin as pk

# real PiperX: commanded open-80 stops at 69.8 mm (BRIEF "Updates", rig 2026-11-05); the URDF allows 0..100 mm
MAX_WIDTH = 0.0698


class ParallelGripper:
    def __init__(self, urdf=pk.URDF, prefix="left_", base="gripper_base", fingers=("gripper_link1", "gripper_link2"),
                 tcp="tcp", width_joint="gripper", max_width=MAX_WIDTH, name="piperx"):
        self.rig = pk.Rig(urdf)
        self.prefix, self.name, self.max_width = prefix, name, float(max_width)
        self.base, self.fingers, self.tcp = prefix + base, tuple(prefix + f for f in fingers), prefix + tcp
        self.width_joint = prefix + width_joint
        self.links = (self.base,) + self.fingers
        self._stl = {}
        for ln in self.links:
            uri = self.rig.links[ln].find("collision/geometry/mesh").get("filename").split("/meshes/", 1)[1]
            V = pk.read_stl(os.path.join(pk.DESC, "meshes", uri))
            self._stl[ln] = (V, np.arange(len(V)).reshape(-1, 3), uri)
        arm = prefix.rstrip("_") or None
        self._arm = arm if arm in pk.ARMS else None
        self.pad = self.rig.finger_pad(self._arm) if self._arm else None
        T = self.T_tcp(0.0)
        self.T_base_tcp = np.linalg.inv(T[self.base])          # TCP pose in the gripper base frame
        tips = [self.meshes(0.0)[f][0][:, 2].max() for f in self.fingers]
        self.fingertip_z = float(max(tips))                     # along the approach, TCP frame

    def T_tcp(self, width):
        """{link: 4x4 pose in the TCP frame} with the jaws `width` apart."""
        T = self.rig.fk({self.width_joint: float(width)}, arm=self._arm)
        Ti = np.linalg.inv(T[self.tcp])
        return {ln: Ti @ T[ln] for ln in self.links}

    def meshes(self, width):
        """{link: (V (N,3), F (M,3))} in the TCP frame with the jaws `width` apart (triangle soup, unmerged)."""
        out = {}
        for ln, M in self.T_tcp(width).items():
            V, F, _ = self._stl[ln]
            out[ln] = (V @ M[:3, :3].T + M[:3, 3], F)
        return out

    def mesh_files(self):
        """{link: mesh path relative to planning/robot_description/meshes}."""
        return {ln: v[2] for ln, v in self._stl.items()}

    def pad_centre(self):
        """Centre of the finger contact face in the TCP frame (x = 0, between the jaws)."""
        if self.pad is None:
            return np.array([0.0, 0.0, 0.0])
        yz = self.pad["tris"].reshape(-1, 2)
        return np.array([0.0, 0.5 * (yz[:, 0].min() + yz[:, 0].max()), self.pad["z_mid"]])
