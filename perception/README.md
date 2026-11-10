# Perception (step 1): masks + 6D pose of any known object

One image, `autodemo-perception-pose:latest` (`./run.sh pose-build`, `docker/Dockerfile.pose`: segmenter requirements +
Open3D + FoundationPose + Rerun; FoundationPose, nvdiffrast and pytorch3d are built from the pinned clones that
`ThirdParty/fetch.sh` puts in `ThirdParty/<module>/src` (+ `ThirdParty/<module>/patches`; build context = repo root,
`docker/Dockerfile.pose.dockerignore`); sm_86/sm_89, i.e. tokyo04's L4 or the rig GPU, NOT the laptop). Weights are not baked in:
HF weights download into `perception/.cache/` (git-ignored, mounted as HF_HOME), FoundationPose weights live in
`perception/.cache/foundationpose/`. Everything object-specific (prompts, SigLIP descriptions, instance counts, symmetry,
up axis, zoom crops, task role, which objects a scene has) is in `object_models/objects.yaml`; meshes and dimensions in
`object_models/<model>/model.json`.

## Segmentation: Grounding DINO + SAM 2.1 + SigLIP
Default segmenter `gdino-base+sam2.1-large+siglip`.
How it works (`segmentation/segmenter.py`): Grounding DINO base gets all phrases in one text prompt
(fp16, box/text threshold 0.25) -> up to 10 candidate boxes -> SAM 2.1 large masks every box (bf16) ->
SigLIP so400m/14-384 classifies each masked crop (outside the mask white) over one description per object (objects.yaml
`description`, else its first prompt) plus
scene negatives ("a beige floor", "a grey wall", "a black robot gripper", "a grey robot arm"). A candidate
takes the object SigLIP prefers (dropped if a negative wins); score = det x p_verifier; best candidate per object.

Why this combination (dev frames, logs/t5_dev_*.log in the session folder; benchmark in metrics/t5/run1):
- Grounding DINO base/tiny + SAM 2.1 already give IoU 0.98-0.99 on the scene camera. In the wrist views
  (close-ups at home pose) GDINO alone hallucinates: the floor as "beige plate", the gripper fingers as
  "tub", the close-up bin as "pink bowl". The zero-shot check removes these. CLIP ViT-L/14 as the checker
  made 3-5/45 mistakes on the dev candidates (the close-up bin in the right wrist view became "a grey robot
  arm": one official FAIL, logs/t5_run2_clip_fail.log); SigLIP so400m made 1/45 (a 1160 px plate sliver).
- OWLv2 (base/large) missed the plate and swapped labels on these renders; MM-Grounding-DINO large ran out
  of memory on the 8 GB GPU at its default 800x1333 input.
- The bin phrase "dark blue plastic tub" scored highest of navy bin / blue tub / storage bin / black tub.

## Pipeline input: captures
`./run.sh seg-capture [DIR]` (simulation/bridge/capture_frames.py, gz image) writes one synchronized set (same sim stamp)
per camera: `DIR/<cam>/{color.png, depth.npy (float32 m, 0 = invalid), depth_mm.png, camera_info.json}` and
`DIR/meta.json` (arm joints). `camera_info.json` has the colour and depth K, sizes and the camera pose in the
world (gz sensor frame; the sim's FK of the rig = URDF FK). `DIR/gt/<cam>_labels.png` are the segmentation
camera labels (plate 30, bowl 40, bin 50, cup 60) for SCORERS only: the pipeline never reads them, and nothing reads
object poses. The capture world adds scorer-only segmentation cameras to the wrist cams (`--wrist-seg`).

`./run.sh pose-capture OUT [table_clean|vials] [LAYOUT] [JITTER]` does the same for any layout and adds
`gt/object_poses.json` (world poses of every object incl. the static ones; scorer only).

## Segmenter interface
```python
from perception.segmentation.segmenter import make_segmenter
from perception.capture_io import segment_objects
from perception.pose.estimator import load_specs
seg = make_segmenter("gdino-base+sam2.1-large+siglip")
dets = seg.segment(rgb, {"<key>": ["<phrase>", ...]}, instances={"<key>": 3})   # {key or key_i: Detection}
dets[k].mask, .box, .score, .mask_score, .phrase                                # mask HxW bool in the colour image
specs, scenes = load_specs()
segment_objects(seg, capture_dir, out_dir, scenes["vials"], specs)              # objects.yaml prompts / instances / zoom
```
`Segmenter.segment(rgb, prompts, instances)` is the swap point: a SAM 3.x back-end only implements that method and
registers a name in `make_segmenter`. Masks are written as `<out>/<cam>/<key>[_i]_mask.png` (+ detections.json,
overlay.png). For the scene camera the depth image has other intrinsics (848x480 vs 1280x720, same optical frame):
`pose/rgbd.depth_points` reprojects with both K's.

## 6D pose of any known mesh: `pose/estimator.py`
One estimator for any object with a mesh: (rgb, depth, K, mask, mesh) -> pose of the mesh frame (bottom centre, z up: the
same T_obj execution already uses). **A new asset = its model dir + one entry in `object_models/objects.yaml`** (mesh dir,
prompt, instances, symmetry, up_axis, optional zoom / role); `estimator.py` holds no object names
(`python3 tools/tests/check_generic_pose.py`, quick tier static step).

- Learned part: NVlabs FoundationPose (model-based registration, commit a1b694b, `ThirdParty/foundationpose/MANIFEST`; weights refiner 2023-10-28-18-33-37 /
  scorer 2024-01-11-20-02-45, `perception/.cache/foundationpose/`, git-ignored) in the image `autodemo-perception-pose`
  (`./run.sh pose-build`, `docker/Dockerfile.pose`: torch 2.7.1 cu128 devel + nvdiffrast 0.4.0 + pytorch3d 0.7.9 CPU + warp
  1.8.1, built for sm_86/sm_89). Runs on tokyo04 (L4) / an Ada GPU, NOT on the laptop (Blackwell unsupported upstream).
  Render-and-compare colours come from model.json (`colour_rgb`, or per-part `visuals`).
- Per capture (`estimate_capture`): every instance mask in every camera, largest first -> FoundationPose (depth outside the
  dilated mask zeroed) -> best 3 hypotheses -> 6-DoF point-to-plane ICP on the object's cloud fused over all cameras (only
  masks the pose explains) -> depth-consistency score (posed mesh rendered into every camera vs observed depth) ->
  one physical instance per position cluster; masks already explained are skipped, a merged mask is re-registered on its
  unexplained rest -> symmetry canonicalisation (`canonicalize`: z_continuous -> mesh x toward world x, z_discrete N ->
  yaw in (-180/N, 180/N]). Backend `cpu` = same pipeline with geometric hypotheses (no GPU; slow, ~10 s/object).
- Capture I/O: `pose/rgbd.py` (camera_info -> intrinsics + world pose, depth -> colour pixel -> world points, RANSAC table
  plane). Overlays of the posed meshes: `pose/overlay.py` (`<out>/overlay_<cam>.png`); 3D view: `pose/rerun_view.py`
  (`<out>/perceive.rrd`, rerun-sdk 0.24.1: open with the same viewer version).
- Relations (`pose/relations.py`, posed meshes + model.json only; objects.yaml `role` picks the adapter's job): in_bin
  (item centre inside a container's volume), on_top_of, tilt / lying (posed `up_axis`), rack slots from the holder's
  model.json `holes`, receptacle occupancy from `inner_floor`, positional slot / dish names. No grasps: execution/
  computes its own candidates from `T_obj`.
- Service (`service/server.py`, `./run.sh seg-serve`, started by every sim mode that needs perception): `/perceive`
  (objects.yaml scene `table`) and `/perceive_vials` (scene `vials`) = segment (objects.yaml prompts) -> `estimate_capture`
  -> relations adapter -> `{"results", "relations", "detections", "timings", "estimate", "rerun"}` + `<out>/perception.json`.
  `/estimate` = one view, one object. Backend: `"backend"` in the request, else `$AUTODEMO_POSE_BACKEND`, else
  `foundationpose`; `cpu` is the no-GPU fallback of the same pipeline.
- Client (`service/client.py`, numpy + stdlib, works in the gz and MoveIt images): `perceive(capture_dir, out_dir)`,
  `perceive_vials(...)`, `segment(rgb, prompts)`, `segment_capture(...)` (no prompts: the objects.yaml prompts of `"scene"`).
- Tests: `./run.sh pose-test` (tools/tests/pose_gt_test.py) on `tools/fixtures/sim/{grasp,pose}_cap*` vs sim GT (PASS =
  every object within 3 mm / 4 deg modulo symmetry, lying / upright right); `./run.sh seg-test` (masks vs sim labels);
  quick tier `tools/tests/perception_offline.py` (both on the fixtures + a GT-free real-capture sanity check).
