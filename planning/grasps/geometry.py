"""Grasp geometry of a parallel gripper (planning/grasps/gripper.py) on an object mesh, object + gripper only (no scene).

For each TCP pose T_obj_tcp (object mesh frame):
  jaw_width   closing the jaws from max_width: the gap at which both fingers touch the object (each finger's inner surface
              rasterised on a 1 mm (Y, Z) grid, recesses included; the object is assumed to slide along the jaw axis)
  shift       how far the object has to slide along the jaw axis for both fingers to touch (0 = centred between the jaws)
  contacts    object surface samples within 1 mm of each finger's touching surface: centroid (TCP frame), distance of the
              centroid from the pad centre, fraction of the contact samples on the flat pad (gripper.pad triangles);
              the object between the closed jaws inside the pad's Y span: fraction on the pad (a tube held across its
              axis: its cross-section on the pad, cf. execution/vial_task.py VialGeometry.grasp_fit), reach past the tips
  collisions  gripper links (base housing, fingers) vs the object at the open jaws and at jaw_width with the jaws centred
              on the object (python-fcl on the visual mesh), and the deepest gripper surface sample inside the object
              (convex collision pieces of model.json, else signed distance)
Needs trimesh (+ python-fcl for the collision flags).
"""
import numpy as np
import trimesh

CELL = 0.001        # (Y, Z) raster of the finger surfaces [m]
TOUCH = 0.001       # contact band [m]


def load_model(model_dir):
    """(trimesh of the visual mesh, model.json dict, [convex collision pieces]) of a perception/object_models/<model>/."""
    import json
    import os
    meta = json.load(open(os.path.join(model_dir, "model.json")))
    m = trimesh.load(os.path.join(model_dir, meta.get("visual", os.path.basename(model_dir) + ".obj")), force="mesh")
    pieces = [trimesh.load(os.path.join(model_dir, c), force="mesh") for c in meta.get("collision", [])]
    return m, meta, pieces


class GraspGeometry:
    def __init__(self, gripper, obj_mesh, pieces=(), n_obj=40000, n_grip=6000, seed=0):
        """pieces: the object's convex collision pieces (model.json "collision"): penetration depth = deepest gripper
        sample below the hull faces of any piece (exact for convex pieces, fast); none -> signed distance to obj_mesh."""
        self.g, self.obj = gripper, obj_mesh
        self.planes = []
        for p in pieces:
            h = p.convex_hull
            self.planes.append((h.face_normals, np.einsum("ij,ij->i", h.face_normals, h.triangles[:, 0])))
        rng = np.random.default_rng(seed)
        P, _ = trimesh.sample.sample_surface(obj_mesh, n_obj, seed=rng)
        self.P = np.vstack([P, obj_mesh.vertices])
        M0 = gripper.meshes(0.0)
        # finger surfaces with the jaws closed: per (Y, Z) cell the innermost |x| (0 on the pad, > 0 where recessed)
        self.recess, self.lo = [], None
        allyz = np.vstack([M0[f][0][:, 1:] for f in gripper.fingers])
        self.lo = allyz.min(0) - CELL
        self.shape = tuple(np.ceil((allyz.max(0) + CELL - self.lo) / CELL).astype(int) + 1)
        for f in gripper.fingers:
            V, F = M0[f]
            S, _ = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), 400000, seed=rng)
            S = np.vstack([S, V])
            ij = self._cell(S[:, 1:])
            r = np.full(self.shape, np.inf)
            np.minimum.at(r, (ij[:, 0], ij[:, 1]), np.abs(S[:, 0]))
            self.recess.append(r)
        self.side = [np.sign(M0[f][0][:, 0].mean()) for f in gripper.fingers]   # +x / -x finger
        self.links = {}
        for ln, (V, F) in M0.items():
            self.links[ln] = trimesh.Trimesh(V, F, process=True)
        self.grip_samples = {}
        for ln, m in self.links.items():
            self.grip_samples[ln] = trimesh.sample.sample_surface(m, n_grip, seed=rng)[0]
        self._cm = None

    def _cell(self, yz):
        ij = np.floor((yz - self.lo) / CELL).astype(int)
        return np.clip(ij, 0, np.array(self.shape) - 1)

    def _inside_grid(self, yz):
        return np.all((yz >= self.lo) & (yz < self.lo + CELL * (np.array(self.shape) - 1)), axis=1)

    def on_pad(self, yz):
        """Bool per (Y, Z) point: inside the pad triangles."""
        if self.g.pad is None:
            return np.zeros(len(yz), bool)
        T = self.g.pad["tris"]
        A, B, C = (T[:, i][None] for i in range(3))
        q = yz[:, None, :]

        def side(a, b):
            return (b[..., 0] - a[..., 0]) * (q[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (q[..., 0] - a[..., 0])
        s1, s2, s3 = side(A, B), side(B, C), side(C, A)
        return (((s1 >= -1e-12) & (s2 >= -1e-12) & (s3 >= -1e-12)) | ((s1 <= 1e-12) & (s2 <= 1e-12) & (s3 <= 1e-12))).any(1)

    def jaw(self, T_obj_tcp):
        """Jaw width / shift / contact stats for one TCP pose (see the module doc). None width = nothing between the jaws."""
        g, wmax = self.g, self.g.max_width
        Q0 = (self.P - T_obj_tcp[:3, 3]) @ T_obj_tcp[:3, :3]         # object samples in the TCP frame
        Q = Q0
        inside = self._inside_grid(Q[:, 1:]) & (np.abs(Q[:, 0]) <= wmax / 2)
        Q = Q[inside]
        out = dict(width=None, shift=None, n_between=int(len(Q)))
        if len(Q) == 0:
            return out
        ij = self._cell(Q[:, 1:])
        reach, idx = [], []
        for k, (r, s) in enumerate(zip(self.recess, self.side)):
            rr = r[ij[:, 0], ij[:, 1]]
            ok = np.isfinite(rr)
            # finger k touches when its half-gap equals s*x - recess for some sample in its shadow
            v = np.where(ok, s * Q[:, 0] - rr, -np.inf)
            reach.append(v.max())
            idx.append(v)
        if not np.isfinite(reach[0]) or not np.isfinite(reach[1]):
            return out
        a, b = reach
        width = a + b
        out.update(width=float(width), shift=float((a - b) / 2))
        cs = []
        for k, v in enumerate(idx):
            c = Q[v >= reach[k] - TOUCH]
            cs.append(c)
        allc = np.vstack(cs)
        pc = g.pad_centre()
        cen = allc.mean(0)
        onp = self.on_pad(allc[:, 1:])
        # the object between the closed jaws (centred on it) within the pad's Y span: fraction on the pad (for a tube held
        # across its axis = how much of its cross-section lies on the pad), and how far it reaches past the fingertips
        yz = g.pad["tris"].reshape(-1, 2) if g.pad is not None else np.zeros((1, 2))
        bt = Q0[(np.abs(Q0[:, 0] - out["shift"]) <= width / 2 + TOUCH) & (Q0[:, 1] >= yz[:, 0].min())
                & (Q0[:, 1] <= yz[:, 0].max()) & (Q0[:, 2] >= self.lo[1])]
        out.update(section_on_pad_frac=float(self.on_pad(bt[:, 1:]).mean()) if len(bt) else None,
                   past_tip=float(bt[:, 2].max() - g.fingertip_z) if len(bt) else None)
        out.update(contact_centre_tcp=cen.tolist(),
                   pad_dist=float(np.linalg.norm(cen[1:] - pc[1:])), pad_dz=float(cen[2] - pc[2]),
                   pad_dy=float(cen[1] - pc[1]), on_pad_frac=float(onp.mean()),
                   contact_span_z=float(allc[:, 2].max() - allc[:, 2].min()),
                   n_contact=int(len(allc)))
        return out

    @staticmethod
    def _shift(x):
        T = np.eye(4)
        T[0, 3] = x
        return T

    def depth_inside(self, S):
        """Deepest of the points S (object frame) inside the object [m] (0 = none inside)."""
        if self.planes:
            d = 0.0
            for n, c in self.planes:
                pen = (c[None] - S @ n.T).min(1)                      # > 0: inside this convex piece, = depth
                d = max(d, float(pen.max()))
            return d
        return max(0.0, float(trimesh.proximity.signed_distance(self.obj, S).max()))   # > 0 inside

    def collisions(self, T_obj_tcp, width, shift=0.0):
        """{link: in collision} at the jaws `width` apart + the deepest gripper sample inside the object [m].
        shift: the hand moved this far along its jaw axis (jaw()'s shift centres the closed jaws on the object)."""
        import fcl
        if self._cm is None:
            from trimesh.collision import mesh_to_BVH
            self._cm = fcl.CollisionObject(mesh_to_BVH(self.obj), fcl.Transform())
            self._bvh = {ln: mesh_to_BVH(m) for ln, m in self.links.items()}
        Tw = self.g.T_tcp(width)
        T0 = self.g.T_tcp(0.0)
        hit, depth = {}, 0.0
        lo, hi = self.obj.bounds[0] - 0.002, self.obj.bounds[1] + 0.002
        for ln, m in self.links.items():
            D = Tw[ln] @ np.linalg.inv(T0[ln])                      # link motion from closed to `width`
            T = T_obj_tcp @ self._shift(shift) @ D
            o = fcl.CollisionObject(self._bvh[ln], fcl.Transform(T[:3, :3], T[:3, 3]))
            hit[ln] = fcl.collide(o, self._cm, fcl.CollisionRequest(), fcl.CollisionResult()) > 0
            if hit[ln]:
                S = self.grip_samples[ln] @ T[:3, :3].T + T[:3, 3]
                S = S[np.all((S >= lo) & (S <= hi), axis=1)]
                if len(S):
                    depth = max(depth, self.depth_inside(S))
        return hit, depth
