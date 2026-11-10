# planning/grasps: offline grasps for the PiperX gripper on object model meshes

Object + gripper only: no scene, no reachability (MoveIt filters later). Offline asset prep, except `candidates.py`
(run time, step 2: both pick tasks use it).

| File | What | Runs in |
|---|---|---|
| `gripper.py` | `ParallelGripper`: PiperX base + fingers from the rig URDF, in the TCP frame, at any jaw width; finger pad | numpy |
| `geometry.py` | jaw width at contact, object shift along the jaw, contact centre vs the pad, open/closed collisions + penetration | trimesh, python-fcl |
| `candidates.py` | RUN TIME (step 2): an object's grasps file (objects.yaml `grasps`) -> world TCP poses at the step-1 pose -> task rule (pad-centre height, CoM distance, approach / jaw vs the object axis, approach elevation / heading from the arm base) -> ranked (score + preferred approach [+ CoM]); twins; used by `execution/vial_task.py` and `execution/table_clean_loop.py` | numpy, yaml (MoveIt image) |
| `antipodal.py` | antipodal grasps (trimesh rays + friction cone + python-fcl on the real gripper meshes) for any model dir -> grasps .npz | trimesh, python-fcl, rtree (CPU) |
| `graspgenx_gripper.py` | headless equivalent of GraspGen-X's gripper wizard: writes `<assets>/x_grippers/piperx/` | trimesh |
| `graspgenx_generate.py` | GraspGen-X grasps for any model dir / objects.yaml key + gripper dir -> grasps .npz | GraspGen-X venv (GPU) |
| `grasp_metrics.py` | generic quality metrics of any grasps .npz on its mesh -> JSON (+ per-grasp features .npz) | trimesh, python-fcl |
| `render_grasps.py` | MP4: the mesh alone, turning, gripper at the top-N grasps coloured by score; several .npz = side-by-side panels; `--features/--where` = only grasps matching a metrics expression | pyrender (EGL) |
| `graspgenx_piperx_config.json` | the GraspGen-X `config.json` written for the PiperX (record; regenerate with `graspgenx_gripper.py`) | - |

## Grasps .npz format (e.g. `assets/vial/grasps/piperx_graspgenx.npz`)
Sorted by score, best first.
- `T_obj_tcp` (N,4,4) float32: PiperX TCP pose in the object MESH frame (model.json frame). TCP = `<arm>_tcp` of the URDF:
  X = jaw opening, Y = Z x X, Z = approach; the fingertips are 18 mm past the TCP along Z, the pad centre +0.9 mm.
  The gripper is symmetric: T and T rotated 180 deg about Z are the same grasp.
- `score` (N,) float32: the method's score 0..1 (GraspGen-X: discriminator confidence).
- `width` (N,) float32: jaw gap at contact [m] from `geometry.py` (NaN = nothing between the jaws).
- `meta`: JSON string (method, gripper, mesh, `mesh_sha256`, commits, parameters). `mesh_sha256` = `candidates.mesh_sha256`
  of the visual mesh (comment lines skipped); `candidates.py` refuses a file whose hash is not the current mesh's.
- Stored as `assets/<obj>/grasps/<gripper>_<method>.npz`, named by the object's objects.yaml `grasps:`.
- `contacts` (N,2,3) float32, optional (antipodal.py): the two sampled contact points, object frame.

## Antipodal sampler (CPU, laptop or box; pip deps in `requirements.txt`)
```bash
python3 -m planning.grasps.antipodal --model_dir assets/vial --out assets/vial/grasps/piperx_antipodal.npz
# thin walls / shallow features (table objects): also contacts 8 / 14 mm toward the fingertips (tips clear of the floor)
for o in plate:400 bowl:400 cup:300; do python3 -m planning.grasps.antipodal --model_dir assets/${o%%:*} \
  --out assets/${o%%:*}/grasps/piperx_antipodal.npz --points ${o##*:} --depths 0,0.008,0.014; done
```
250 surface samples -> ray to the opposite surface (<= stroke) -> friction cone (mu 0.4) -> contact midpoint on the pad
centre, 24 approach directions around the jaw axis (random phase) -> python-fcl: no link (fingers, housing) in the object
with the jaws open (at the grasp and backed off 1..6 cm along the approach) or closed on the pair (+1 mm; at the jaw
gap at contact if larger: a flat pad on a curved wall touches first) -> score
0.5 antipodality + 0.3 pad centring + 0.2 width margin. Vial: 2648 grasps in ~35 s on one laptop core. Laptop venv used:
`~/clutterbot/AutoDemo_archive/autodemo/grasp_venv` (python3 -m venv + `pip install -r planning/grasps/requirements.txt`).

## GraspGen-X on tokyo04 (pins + venv recipe: `ThirdParty/graspgenx/MANIFEST`)
```bash
cd ~/autodemo; ThirdParty/fetch.sh graspgenx            # GraspGen-X 44eb1d7 + checkpoints 7c83404 (release: gen epoch_736, dis epoch_1056) -> ThirdParty/graspgenx/src
# once: the venv ThirdParty/graspgenx/src/.venv (uv venv + uv pip, NOT uv sync; commands in ThirdParty/graspgenx/MANIFEST)
P=ThirdParty/graspgenx/src/.venv/bin/python; O=~/graspgenx_out
$P -m planning.grasps.graspgenx_gripper --out $O/x_grippers/piperx
$P -m planning.grasps.graspgenx_generate --object vial --gripper_dir $O/x_grippers/piperx --out $O/grasps_graspgenx.npz
$P -m planning.grasps.grasp_metrics --grasps $O/grasps_graspgenx.npz --model_dir assets/vial \
   --regions cone:0:0.0163,body:0.0163:0.1025,cap:0.1025:0.1195 --use_case "left_cap=(region=='cap') & (elev_deg<=75)" --out m.json
PYOPENGL_PLATFORM=egl $P -m planning.grasps.render_grasps --model_dir assets/vial --grasps $O/grasps_graspgenx.npz --out v.mp4
```
(The repo is a one-way mutagen replica on the box: write outputs outside ~/autodemo and rsync them back.)

### How the PiperX GraspGen-X config is made (`graspgenx_gripper.py`)
The wizard (`scripts/gripper_config_wizard.py`) is a browser GUI; the script writes the same files from our URDF:
canonical frame = our TCP axes with the origin at `gripper_base` (`base_rotation` = Rz(+90 deg); TCP = canonical + 0.12 m
along Z, stored as `autodemo.T_canonical_tcp`); open = 69.8 mm (real PiperX max), close = 0; open sweep box = jaw gap x
the flat finger pad (32.9 x 34.2 mm, centre 0.9 mm past the TCP); half-open box = x halved (wizard default); fingertip =
the real tip (0.138 m from the base, as GraspGen-X's own scripted exporters do; the wizard writes the box centre);
standoff [0, z/2], symmetric, parallel_2f. `--box finger` writes the wizard's untouched initial guess (finger bboxes,
56 x 76.5 mm) instead.
