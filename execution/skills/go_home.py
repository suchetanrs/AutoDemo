"""go_home(arm) (arm = "left" | "right" | "both"): recovery after a failure: nothing held in the scene, gripper(s)
open, free move home (the hand(s) may touch `touch`), gripper(s) closed. -> whether home was reached."""
from execution.skills.base import Skill


class GoHome(Skill):
    def __call__(self, arm, touch=(), release=None, open_width=0.055):
        arms = ("left", "right") if arm == "both" else (arm,)
        if release and self.pc.object_pose(release).get("attached_to"):
            self.pc.detach(release)
        for a in arms:
            self.pc.open(a, open_width)
        r = self.pc.move_joints(arm, "home", touch=list(touch))
        for a in arms:
            self.pc.close(a)
        return r["ok"]
