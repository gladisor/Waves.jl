# Waves.jl (ICRA 2025, "Acoustic Wave Manipulation Through Sparse Robotic Actuation")
# Headless CPU replication image: 2D acoustic wave equation with PML, scatterer
# design spaces, WaveEnv gym environment, energy separation (total / incident /
# scattered) and episode data generation with a random design policy.
#
# Build:
#   docker build --progress=plain -t osrr/gladisor__waves.jl:demo .
# Run the demo (CPU only; writes PNG/MP4/BSON outputs to $WAVES_OUT):
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#       -v "$PWD/out:/out" -e WAVES_OUT=/out osrr/gladisor__waves.jl:demo
# Demo knobs (environment variables): WAVES_GRID (default 700, as in the paper),
#   WAVES_ACTIONS (default 4), WAVES_STEPS (integration steps per action, default 100).
# Upstream unit test only:
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/gladisor__waves.jl:demo \
#       julia --project=/opt/waves /opt/waves/test/operators.jl
#
# Notes: the repository ships no Manifest.toml or [compat]; docker/setup_env.jl pins
# Flux 0.13 / ReinforcementLearning 0.10 (via docker/Manifest.toml) on a copy of the
# project inside the image.  The MPC controller (scripts/mpc.jl) needs trained model
# checkpoints that are not released, and training is out of scope here.
FROM julia:1.9.4-bookworm

ENV JULIA_NUM_THREADS=3 \
    JULIA_PKG_PRECOMPILE_AUTO=0 \
    JULIA_NUM_PRECOMPILE_TASKS=3 \
    JULIA_CUDA_USE_BINARYBUILDER=false \
    JULIA_DEPOT_PATH=/opt/julia-depot \
    JULIA_PROJECT=/opt/waves \
    GKSwstype=nul

RUN useradd --create-home --uid 1000 waves \
    && mkdir -p /opt/julia-depot /opt/waves /out \
    && chown -R waves:waves /opt/julia-depot /opt/waves /out

USER waves
WORKDIR /opt/waves

COPY --chown=waves:waves Project.toml /opt/waves/Project.toml
COPY --chown=waves:waves docker/setup_env.jl docker/Manifest.toml /opt/waves/docker/
COPY --chown=waves:waves src /opt/waves/src
RUN julia --startup-file=no /opt/waves/docker/setup_env.jl /opt/waves /opt/waves/docker/Manifest.toml

COPY --chown=waves:waves test /opt/waves/test
COPY --chown=waves:waves scripts /opt/waves/scripts
COPY --chown=waves:waves docker /opt/waves/docker
RUN julia --startup-file=no -e 'using Waves; println("Waves loaded")'

ENV WAVES_OUT=/out
CMD ["julia", "--startup-file=no", "/opt/waves/docker/demo.jl"]
