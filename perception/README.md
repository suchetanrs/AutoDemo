# Perception (task 5): text-prompted masks

Own image `autodemo-perception:latest` (`./run.sh seg-build`, PyTorch 2.7.1 + CUDA 12.8 for the RTX 5060 /
sm_120; HF transformers). Weights download on first use into `perception/.cache/` (git-ignored, mounted as
HF_HOME). Default segmenter: **Grounding DINO base + SAM 2.1 large + SigLIP check** (`gdino-base+sam2.1-large+siglip`).

How it works (`autodemo_perception/segmenter.py`): Grounding DINO base gets all phrases in one text prompt
(fp16, box/text threshold 0.25) -> up to 10 candidate boxes -> SAM 2.1 large masks every box (bf16) ->
SigLIP so400m/14-384 classifies each masked crop (outside the mask white) over one description per object plus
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
camera labels (plate 30, bowl 40, bin 50) for SCORERS only: the pipeline never reads them, and nothing reads
object poses. The capture world adds scorer-only segmentation cameras to the wrist cams (`--wrist-seg`).

## Interface for tasks 6/7
Python (inside this image):
```python
from perception.segmentation.segmenter import make_segmenter, DEFAULT_PROMPTS
seg = make_segmenter("gdino-base+sam2.1-large+siglip")
dets = seg.segment(rgb)   # DEFAULT_PROMPTS = {"plate": ["beige plate"], "bowl": ["pink bowl"], "bin": ["dark blue plastic tub"]}
dets["plate"].mask, .box, .score, .mask_score, .phrase   # mask HxW bool in the colour image
```
`Segmenter.segment(rgb, prompts) -> {object: Detection}` is the swap point: a SAM 3.x back-end only implements
that method and registers a name in `make_segmenter`.

HTTP (`./run.sh seg-serve`, 127.0.0.1:47200; client `autodemo_perception/client.py` needs only numpy):
```python
from perception.service.client import segment, segment_capture
dets = segment(rgb)                     # {obj: {"mask": bool HxW, "score", "mask_score", "box", "phrase"}}
segment_capture("/demo/output/seg_capture", "/demo/output/seg_capture/masks")   # file based
```
`segment_capture` writes `<out>/<cam>/{<obj>_mask.png, detections.json, overlay.png}`. Masks are in the colour
image; for the scene camera the depth image has other intrinsics (848x480 vs 1280x720, same optical frame):
reproject with both K's.

Task 7 (closed loop): `POST /perceive` / `client.perceive(capture_dir, out_dir)` (service started from the grasp image,
`autodemo-perception-grasp`, by `./run.sh table-clean*`) = segment every camera into `<out>/masks/`, then
`grasp_pose.estimate_all` (poses, grasps, bin drop point; no IK check) and `in_bin` per plate/bowl (median of the
fused cloud inside the estimated bin footprint: already cleared). Writes `<out>/perception.json` + renders.

## Test
`./run.sh seg-test`: 3 fresh sim captures (run 1 nominal, runs 2-3 with object poses +-2 cm / +-10 deg and
lights x0.85-1.15), then `tools.tests.seg_test` scores IoU per camera/object against the labels
(visible objects need IoU >= 0.7; detections of absent objects fail). `SEG_MODELS=a,b,...` benchmarks more
models (names in `segmenter.DETECTORS` / `SAMS`).

# Grasp poses (task 6): `autodemo_perception/grasp_pose.py`

Grasp poses for the plate and bowl and the bin drop point, from perception only: task 5 masks + depth +
camera intrinsics/pose (`camera_info.json`) + the known meshes in `perception/object_models/` (they would exist on the
real rig too). No sim object pose is read (`<capture>/gt/` is for the scorer). CPU only, ~3-5 s per capture.
Image `autodemo-perception-grasp:latest` = this image + Open3D (`perception/docker/Dockerfile.grasp`,
`./run.sh grasp-build`), so one container can segment and estimate.

Method (model-free + known-mesh registration):
1. Per camera, every valid depth pixel (not a depth edge: 3x3 range < 1 cm) is back-projected with the depth K,
   projected into the colour image with the colour K (same optical frame in sim; a `T_color_depth` in
   `camera_info.json` is applied if present), kept if inside the mask eroded by 3 px, and moved to the world
   with the camera pose. Views with >= 1500 mask pixels are fused (scene cam always; the left wrist adds the
   bowl, the right wrist the bin). Voxel 3 mm + statistical outlier removal (Open3D).
2. Table plane: RANSAC (Open3D) on scene-camera points outside all masks -> base height of the objects.
3. Initial pose from the scene-camera cloud: plate/bin = PCA box in xy (centre, long-axis yaw mod 180),
   bowl = circle fit to the rim. Then ICP of the mesh (visible-side surface samples, 2 mm spacing) with
   x, y, yaw free and the base on the table, from every yaw hypothesis: plate yaw0 + k*90 deg (the
   3-compartment plate is asymmetric; the dividers make the right flip fit best), bin yaw0 / +90, bowl yaw
   fixed (symmetric). Best = lowest truncated mean residual.
4. Grasps = task 4's grasp definitions in the object frame (`object_grasps`, identical to
   `table_clean_gt.Planner.rim_grasps`) moved by the estimated pose, in task 4's order: plate = vertical pinch
   of the long divider 2 cm beside the T-junction (then the other divider offsets, then rim grasps); bowl =
   front wall (facing world -x) 4 cm below the lip, hand along the 25-deg wall (then +-15/30 deg around the
   rim). Bin: drop point = opening centre at rim height, plus the bin pose (opening `inner_top`).
5. Each grasp is checked for IK (+ 8 cm pre-grasp) with `planning/piperx_ik.py` (right arm, no collisions);
   `grasp` = the first reachable candidate.

```python
from perception.pose.grasp_pose import estimate, estimate_all
r = estimate(capture_dir, "plate", masks=masks_dir)   # masks: dir <cam>/<obj>_mask.png or {cam: {obj: mask}}
r["grasp"]["T"]          # 4x4 TCP pose (world, <arm>_tcp convention: z approach, x closing); 180 deg about z = same grasp
r["grasp"]["label"], r["grasp"]["reachable"], r["grasp"]["q"]   # task 4 label, IK result (right arm)
r["grasps"]              # all candidates, task 4 order;  r["T_obj"] object pose (bottom-centre frame, as perception/object_models/)
r["confidence"]          # 0..1 (fit inliers within 5 mm, cloud size, plate flip margin); r["ok"], r["error"]
estimate(capture_dir, "bin", masks=masks_dir)["drop_point"]   # [x, y, z]; r["T_obj"] for drop planning
res, scene = estimate_all(capture_dir, masks_dir)              # all three, one cloud pass
```
The bin's `T_obj` / the plate's and bowl's `T_obj` can replace the sim poses in task 4's planner
(`table_clean_gt.Planner`), which is how task 7 can reuse the scripted executor.

CLI: `./run.sh grasp-estimate CAPTURE [OUT]` (paths under the repo root; segments first, or reuses
`GRASP_MASKS=dir`) -> `OUT/grasps.json`, `OUT/<cam>_grasp.png` (mesh + grasp drawn into each view),
`OUT/topdown_cloud.png`. In-container: `python -m perception.pose.grasp_pose --capture DIR [--masks DIR] --out DIR`.

Test: `./run.sh grasp-test` (`autodemo_perception/grasp_test.py`): 3 fresh captures (nominal, jittered
+-2 cm / +-10 deg, jittered + plate yaw +`GRASP_YAW` deg), segmentation, estimation, scoring against the sim
poses that `capture_frames.py --gt` stores in `<capture>/gt/object_poses.json` (scorer only). Ground-truth
grasp = task 4's grasp with the same label from the GT pose (bowl: front grasp from the GT centre);
PASS = grasp within 2.5 cm / 15 deg, drop point within 3 cm, every object. `gen_piperx_rig.py --yaw-offset
plate=DEG` sets the large yaw change.
