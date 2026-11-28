# ScalarSyn forward validation for the 3D vortex step

## Grid-only Poisson round trip

Run this first if you do not have a baseline reconstruction. It needs CPU
PyTorch, NumPy, Matplotlib, and one reference velocity file. With the defaults,
put that file at `gt/scalarsyn/velocity_0008.npz`.

```sh
python -m analysis.stage2_poisson_roundtrip --frame 8
```

The command detects the component order and grid layout, centers staggered
velocities, downsamples, computes the curl, and runs the padded Poisson solve.
It writes `ref/results/stage2_poisson_roundtrip.json` and
`stage2_poisson_roundtrip_slice.png` alongside it. The JSON gives interior
velocity errors with and without each field's mean and reports spectral
divergence. The vertical velocity slice shows the original fields, including
their means. Use `--gt-dir` if you have the velocity file elsewhere.

## Full particle validation

Run from the repository root with ScalarSyn ground-truth volumes, scene metadata,
and a baseline reconstruction. The baseline run directory needs `args.json`, a
`frame_gaussians/frame_NNN_gaussian.pth` checkpoint for the chosen starting frame,
and the `window_*_*/inflow_gaussians_epoch_*.pth` checkpoints. Use a baseline run
whose saved inflow covers both the validation and scan intervals.

```sh
uv run --no-sync python -m analysis.stage1_gt_fit --out ref/results/stage1_gt_fit.json

uv run --no-sync python -m analysis.stage2_scalarsyn \
  --baseline log/YOUR_SCALARSYN_RUN \
  --stage1-fit ref/results/stage1_gt_fit.json \
  --frame 8 --steps 10
```

Use `--data-dir` if the scene metadata moved. For a quick run on an available
checkpoint, use `--steps 1 --scan-steps 0`. The full run writes
`ref/results/stage2_scalarsyn.json` and, when the scan runs, a
`stage2_scalarsyn_beta_scan.png` alongside it.

1. **Poisson round trip.** Resolve the ground-truth velocity layout, center its
   components, downsample to a 50 × 75 × 50 grid by default, and solve from its curl.
2. **Particle round trip.** Sample the vorticity share at the saved Gaussian
   positions and recover velocity from their splatted circulation.
3. **One-frame prediction.** Condition both vortex forecasts on the same initial
   reference density. Compare the fitted buoyancy forecast with zero buoyancy
   and persistence using interior relative L2 velocity error. The reference
   velocity retains its mean, so errors include flow the vortex solve cannot recover.
4. **Longer rollout.** Use the particles' own unblurred density for forcing, and
   add saved inflow groups at their original frame with zero circulation. The
   report tracks velocity and density errors, peak speed, spectral divergence,
   circulation and integrated sources, and the CFL limit. The circulation budget
   covers all carried particles, including particles outside the splat domain.
5. **From-rest scan.** Test ten fixed buoyancy values with saved inflow and
   compare density against the reference. The start must have low reference
   density and speed, and inflow must cover the scan. An unavailable or flat scan
   leaves that part of Gate G2 unevaluated.

The validator uses §10's particle-count source sharing, grid viscosity and
transpose stretching. Pass `--stretching corrected` to compare against the
corrected contraction already used by the project's vortex model. The validator
keeps lengths in full-resolution ground-truth cells and time in solver steps,
so it uses the Stage 1 fit's units directly. A negative fitted viscosity is
clamped to zero and the raw fit is recorded. Use `--nu` to choose a nonnegative
value explicitly. The density scale defaults to the Stage 1 ScalarSyn setting
and matters for the longer rollout and scan.

## First camera-training integration check

`python -m analysis.stage2_video_fit` runs a tiny CPU fixture. It creates
synthetic target particle positions at a known buoyancy, checks the autograd
gradient against finite differences, and fits buoyancy for a few iterations.
It requires no scene data.

The CUDA training hook is `vortex_gaussians.video.backward_camera_step`.
Call it where the existing pipeline already has an anchor Gaussian model,
a next-frame camera, renderer settings, background, and a coordinate
transform. Use the same solver units, lengths, and grid origin for the initial
state and camera step. Supply a calibrated density scale and core widths for
that grid. For a motionless start call `state_from_gaussians` with its default
zero circulation. For a developed plume, provide the initial circulation
explicitly when available.

```python
from vortex_gaussians.video import backward_camera_step, state_from_gaussians

initial = state_from_gaussians(
    gaussians, transform, lengths,
    vortex_sigma=vortex_sigma, density_sigma=density_sigma,
    rho_scale=rho_scale,
)
optimizer = torch.optim.Adam([flow.raw_beta], lr=learning_rate)
optimizer.zero_grad()
loss, diagnostics = backward_camera_step(
    flow, initial, dt, gaussians, next_camera, pipe, background,
    transform, lengths,
)
optimizer.step()
```

The hook fits one transition with a fixed particle set and uses the next
camera's RGB image and pixel L1 loss. The production image render requires the
repository's CUDA rasterizer. Check a finite, nonzero buoyancy gradient and
compare it against finite differences on the CUDA run before extending the
hook to additional frames, inflow, and sliding windows.

### Compare a saved render on CPU

Export the observed frame and predicted render from the same camera and time
step as separate PNGs at the same resolution and crop. If either PNG has
transparency, choose the background that was used for rendering.

```sh
python -m analysis.compare_camera_frames \
  --observed observed.png --rendered predicted.png \
  --out ref/results/camera_comparison.png
```

This uses Pillow, NumPy, and Matplotlib. It prints the mean absolute RGB
difference on the `[0, 1]` scale, the mean squared error, and PSNR. It saves
both images and an error heatmap side by side. Saved PNGs may quantize the
color values, so the resulting L1 can differ slightly from the in-memory
training loss.

### Run the standalone one-camera trainer on CUDA

This entry point calls the camera hook directly. It uses the baseline's
`args.json`, a saved anchor Gaussian checkpoint, and the scene's camera
metadata and image for the next frame. The default anchor at frame 0 starts
with zero circulation. Choose `--circulation` with a NumPy array of shape
`[N, 3]` in the checkpoint's Gaussian order if you have initial circulation
for a developed plume.

```sh
uv run --no-sync python -m analysis.train_stage2_video \
  --baseline log/YOUR_SCALARSYN_RUN \
  --data-dir data/smoke/scalarsyn \
  --frame 0 --camera-index 0 --iters 5
```

`--camera-index` selects a camera within the target frame in the chosen
`--split`. `--checkpoint` can point to a saved coarse Gaussian checkpoint
if it lives outside `frame_gaussians/`. Only buoyancy is optimized, and
every iteration starts from the same anchor. By default the grid and
physical units match the ScalarSyn forward validator. Set `--rho-scale`
if using a different density calibration.

The output directory defaults to `ref/results/stage2_camera_fit/`. It
contains `fit.json` with the image L1, buoyancy gradient, and coefficient
at each iteration, plus `rendered.png` and `observed.png`. The final render
uses the coefficient after the last update. A `zero_gradient` status means
the selected transition did not give buoyancy a usable signal.

### Check the first camera run on CPU

Run preflight with the ScalarSyn camera archive extracted under
`data/smoke/scalarsyn`. A baseline checkpoint is optional for this command.

```sh
python -m analysis.train_stage2_video --preflight \
  --data-dir data/smoke/scalarsyn --frame 8 --camera-index 0 \
  --out ref/results/stage2_preflight_frame08
```

Preflight uses the same target-camera selection as the CUDA trainer. It checks
and exports the observed RGB frame and reports its exact dataset path and
resolution in `preflight.json`. If exactly one previous frame matches the
camera pose and intrinsics, it also scores that frame as a persistence
prediction and writes `persistence.png` and `persistence_comparison.png`.
The earlier image predicts that the scene stays unchanged for one frame.

With a saved run, add `--baseline log/YOUR_SCALARSYN_RUN` so preflight uses
the saved camera and scene settings and checks the selected anchor checkpoint.
For a checkpoint outside that run, pass `--checkpoint path/to/frame.pth`.
Preflight checks positions and appearance tensors for shape and finite values,
then reports the number of particles within the solver grid. A camera-only
preflight reports the missing checkpoint explicitly.

For the first CUDA comparison, use the same frame, camera, split, and image
settings as the preflight. Compare the CUDA run's `rendered.png` with the
preflight's `observed.png` using `analysis.compare_camera_frames`; its L1 can
be compared with the persistence score in `preflight.json`.
