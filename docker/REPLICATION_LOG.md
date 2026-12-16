---
venue: ICRA
year: 2025
repo: gladisor__Waves.jl
url: https://github.com/gladisor/Waves.jl
commit: 5696e51
paper: Acoustic Wave Manipulation Through Sparse Robotic Actuation
languages: Julia
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/setup_env.jl, docker/Manifest.toml, docker/demo.jl
base_image: julia:1.9.4-bookworm
gpu_required: optional
data: synthetic
demo: "CPU run of the paper's WaveEnv (700x700 acoustic wave equation with PML, 1 kHz source, movable cylinder): random-policy episode, scattering physics checks, episode BSON/prepare_data pipeline and an untrained AcousticEnergyModel forward pass"
run_command: docker build --progress=plain -t osrr/gladisor__waves.jl:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/out:/out osrr/gladisor__waves.jl:demo
result: partial
result_detail: "[demo] RESULT: PASS on CPU: 700x700 episode 4 actions x 100 RK4 steps in 124 s, energies finite; cylinder at (-7,0) c=3*AIR scattered energy 0.740 vs incident 8.24, sound-speed-matched cylinder 0.0; episode BSON round trip, prepare_data, PNG plots, untrained AEM output (201,3,1); upstream test/operators.jl 2/3 (exp case has an absolute tolerance); paper's MPC results not reproducible (no checkpoints, training out of scope)"
fixes: no Manifest/[compat] -> unused deps (GLMakie, IJulia, Revise, Plots, Dagger, ...) dropped from the image's Project.toml copy, Flux bounded to 0.13 and a resolved docker/Manifest.toml shipped (Flux 0.13.4, CUDA 3.13.1, ReinforcementLearning 0.10.2, Metalhead 0.7.4, CairoMakie 0.11.11); Pkg registry added explicitly before resolve; Flux.device (= CUDA.device) has no CPU method -> demo defines CUDA.device(::Array) = Val{:cpu}(); upstream exp-gradient test re-checked with a relative tolerance
image_size: 2.47 GB
build_minutes: 8
work_minutes: 70
date: "2026-12-16"
---

## Summary

Waves.jl is the Julia code of the ICRA 2025 paper: a gym-like 2D acoustic wave environment (RK4 + PML,
total/incident/scattered energy) with movable cylindrical scatterers, the learned latent-PDE surrogate
(`AcousticEnergyModel`) and baselines (neural ODE, PINN), and a random-shooting MPC (`scripts/mpc.jl`) that
uses the trained surrogate to suppress or focus scattered energy. The repository has a single commit, no
Manifest, no compat bounds, no released datasets or checkpoints, and targets a CUDA GPU.

The image (Julia 1.9.4, Flux 0.13 era packages pinned through a shipped Manifest) runs a headless CPU demo
of the paper's environment on the paper's 700 x 700 grid and prints `[demo] RESULT: PASS`. The simulator
behaves physically (zero scattered energy for a sound-speed-matched cylinder, 9% of the incident energy for
a c = 3*AIR cylinder in the beam), and the data pipeline and model plumbing work. Result `partial`: the
paper's results (MPC energy suppression/focusing with the trained AEM vs NODE vs random) need trained
checkpoints that are not released, and producing them would be neural network training (out of scope).
The run was CPU-only (3 CPUs).

## Repository

- `src/` - module `Waves`: dims/operators/PML, designs (`Cylinders`, `AdjustablePositionScatterers`,
  `DesignSpace`, ...), sources, `AcousticDynamics` + `Integrator`, `WaveEnv` (RLBase env), `Episode` data
  utilities, `model/` (wave/design encoders, `AcousticEnergyModel`, `NODEEnergyModel`, `WaveControlPINN`),
  plotting.
- `scripts/` - `data.jl` (500 random-policy episodes of 200 actions), `main.jl` (training), `mpc.jl` (MPC
  rollouts with checkpoints under `scratch/<dataset>/models/...`), figure scripts. All hard-code GPU devices
  (`Flux.device!(0|1)`) and local `scratch/` data.
- `test/operators.jl` (finite-difference gradient), `test/pinn.jl` (a PINN training experiment, not a test).
- Upstream Project.toml lists 39 deps with no versions; README shows only how to construct and render the env.

## Steps

1. Read the code. The module needs Flux 0.13 (`Flux.Recur`, `using Flux: CUDA`), ReinforcementLearning's
   RLBase API, CairoMakie, Metalhead, BSON. No weights/data anywhere; `scripts/mpc.jl` loads
   `scratch/.../checkpoint.bson` produced by `scripts/main.jl` training -> MPC is out of reach.
2. Dockerfile on `julia:1.9.4-bookworm`, non-root user, depot in `/opt/julia-depot`,
   `JULIA_NUM_THREADS=3`, `JULIA_NUM_PRECOMPILE_TASKS=3` (build parallelism limited to 3).
   `docker/setup_env.jl` edits the image's copy of Project.toml (upstream file untouched).
   - First try: `Pkg.compat` on a project without `src/` -> `expected the file src/Waves.jl to exist`; copy
     `src/` before resolving and edit the TOML directly.
   - `expected package CSV [336ed68f] to be registered` -> add the General registry explicitly.
   - Bounds Flux 0.13 + ReinforcementLearning 0.10 + Metalhead 0.8 + Makie 0.19 -> `Unsatisfiable
     requirements` (ReinforcementLearningCore / CUDA / Setfield). Resolved in a scratch container with only
     `Flux = 0.13`: Flux 0.13.4, CUDA 3.13.1, ReinforcementLearning 0.10.2, Metalhead 0.7.4, CairoMakie
     0.11.11, Makie 0.20.10. That Manifest is shipped as `docker/Manifest.toml` and instantiated in the image.
     Unused heavy deps removed: GLMakie, IJulia, Revise, Plots, Dagger, DistributedArrays, MAT, Loess,
     ReverseDiff, Polynomials, SharedArrays (only used by scripts or not at all).
   - Build: 396 packages precompiled in 372 s; `using Waves` OK. Image 2.47 GB.
3. CPU blocker: `RandomPosGaussianSource` reset and `rand(DesignSpace)` call `Flux.device(x) != Val{:cpu}()`.
   With Flux 0.13, `Flux.device` is `CUDA.device` (re-exported), which only has GPU methods:
   `MethodError(CUDA.device, (Float32[...],))`. No released Flux version defines a `device(x)` returning
   `Val{:cpu}` (searched Flux history), so upstream only ever ran on the GPU, where the comparison is always
   "not CPU". The demo adds `Flux.CUDA.device(::Array) = Val{:cpu}()`; nothing else needed for CPU.
4. Upstream `test/operators.jl`: x^2 and sin cases pass, exp case fails (`all(abs.(e) .< dx)` with exp(x)
   up to e^25 = 7e10 in Float32 -- an absolute tolerance that cannot hold). The demo reports it and re-checks
   with a relative error: max 8.3e-4 < dx = 0.049.
5. `docker/demo.jl` on a 200 x 200 grid first (17.6 s episode), then the paper's 700 x 700 (episode
   124-128 s, total demo ~5.5 min). Visual check of `field.png` (wavefront from (-10,0) distorted by the
   cylinder at (-7,0)) and `energy_signals.png` (incident energy rising with the 1 kHz oscillation).
   Masked quadrant energies are not exercised: `env.jl` builds the mask as a `CUDA.CuArray` (GPU only).

## Result

```
[demo] Julia 1.9.4, threads 3, grid 700x700, 4 actions x 100 steps, output /out
[demo] upstream test/operators.jl: LoadError: Some tests did not pass: 2 passed, 1 failed, 0 errored, 0 broken.
[demo] gradient of exp(x): max relative error 0.0008272071, dx 0.048875812
[demo] ok:   gradient operator on exp(x) within relative tolerance dx
[demo] episode: 4 actions, 400 RK4 steps in 124.3 s
[demo] final scatterer position: Float32[-1.0592318, -7.115859]
[demo] energy at end: total=10.589021 incident=10.589021 scattered=0.0
[demo] ok:   all energy signals finite
[demo] ok:   energies non-negative
[demo] ok:   source injects incident energy
[demo] scatterer at (-7,0), c=3*AIR: scattered=0.7404691 (incident 8.241968)
[demo] scatterer at (-7,0), c=WATER: scattered=0.0 (incident 8.241968)
[demo] ok:   scatterer with c = 3*AIR produces scattered energy
[demo] ok:   sound-speed-matched scatterer produces no scattered energy
[demo] ok:   episode BSON save/load round trip
[demo] ok:   prepare_data built 2 samples (horizon 2)
[demo] ok:   PNG plots written
[demo] untrained AcousticEnergyModel output size (201, 3, 1), target size (201, 3, 1)
[demo] ok:   AcousticEnergyModel forward pass matches target shape
[demo] outputs: energy_signals.png, episode1.bson, field.png
[demo] RESULT: PASS
real	5m31.258s
```

(With 4 actions = 4 ms the wave travels ~6 m from x = -10, so the randomly placed cylinder of the episode is
usually not reached yet and its scattered energy is 0; the controlled check places it in the beam.)

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/gladisor__Waves.jl.git
cd gladisor__Waves.jl
docker build --progress=plain -t osrr/gladisor__waves.jl:demo .
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v "$PWD/out:/out" osrr/gladisor__waves.jl:demo
# longer episode / smaller grid
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e WAVES_ACTIONS=10 osrr/gladisor__waves.jl:demo
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e WAVES_GRID=200 osrr/gladisor__waves.jl:demo
```

## Limitations / notes

- Paper results not reproduced: the MPC experiments (AEM vs NODE vs random, suppression/focusing) need
  trained checkpoints that are not released; training is out of scope. Only the environment/simulator, the
  data pipeline and an untrained model forward pass are verified.
- CPU-only run. A GPU path should work with this Manifest (CUDA.jl 3.13), but it
  was not tested; CUDA 3.13 may not support the host's driver/RTX 3090 toolkit selection without changes.
- Upstream code needs a CPU method for `Flux.device` (provided in the demo, not in upstream files); masked
  energies need a GPU (`CUDA.CuArray` mask in `env.jl`).
- Upstream `test/operators.jl` exp case fails by construction (absolute tolerance); `test/pinn.jl` trains a
  PINN and was not run.
- Package versions are those that resolve today under `Flux 0.13` (Flux 0.13.4 is mid-2022); the authors'
  exact versions are unknown.
- 3 CPUs (`--cpus=3`), `JULIA_NUM_THREADS=3`, `JULIA_NUM_PRECOMPILE_TASKS=3`.

## Reviewer note (2026-12-16)

Partial confirmed. Only the wave simulator in the paper's setup, the episode data pipeline and an untrained model forward pass ran, CPU-only. The paper's MPC results need trained checkpoints, which are not released, and training is out of scope. CPU running needed a one-line `Flux.CUDA.device(::Array)` shim in our demo script, which suggests the upstream code has only run on GPU. The upstream exp test case cannot pass, because its tolerance is absolute.
