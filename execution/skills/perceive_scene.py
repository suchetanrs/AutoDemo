"""perceive_scene(scene, tag) (no arm): /perception/perceive/<scene> (images etc. into OUT/tag) -> (the scene facts'
results of this call, seconds)."""
import json
import os
import time

from execution.skills.base import Fail, Skill, wait


class PerceiveScene(Skill):
    def __call__(self, scene, tag):
        from rclpy.parameter import Parameter
        from rclpy.parameter_client import AsyncParameterClient
        from std_srvs.srv import Trigger
        n, t0 = self.pc.node, time.time()
        params = AsyncParameterClient(n, "perception")
        if params.wait_for_services(10.0):
            wait(params.set_parameters([Parameter("out_dir", value=os.path.join(self.ctx.out, tag))]), 10.0)
        cli = n.create_client(Trigger, f"/perception/perceive/{scene}")
        if not cli.wait_for_service(timeout_sec=60):
            raise Fail(f"perception: no /perception/perceive/{scene}")
        r = wait(cli.call_async(Trigger.Request()), 900.0)
        n.destroy_client(cli)
        if not r.success:
            raise Fail(f"perception: {r.message[:300]}")
        stamp = json.loads(r.message)["stamp"]
        while not (self.ctx.facts and abs(float(self.ctx.facts["stamp"]) - stamp) < 1e-6):
            if time.time() - t0 > 960:
                raise Fail("perception: no scene facts for this call")
            time.sleep(0.02)
        return self.ctx.facts["results"], round(time.time() - t0, 1)
