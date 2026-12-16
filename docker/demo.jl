# Headless CPU demo of Waves.jl (ICRA 2025, "Acoustic Wave Manipulation Through
# Sparse Robotic Actuation").
#
# 1. Runs the upstream operator unit test (test/operators.jl).
# 2. Builds the WaveEnv used for the paper's dataset (scripts/data.jl: 30 m x 30 m
#    water domain on a 700 x 700 grid with PML, 1 kHz Gaussian source at (-10, 0),
#    position-adjustable cylindrical scatterer with c = 3 * AIR) and rolls out one
#    episode with the random design policy (generate_episode!), i.e. the data the
#    surrogate model is trained on.
# 3. Physics checks: energies finite and non-negative, incident energy injected by
#    the source, non-zero scattered energy with a scatterer in the beam, and zero
#    scattered energy when the scatterer has the ambient sound speed.
# 4. Saves the episode (BSON), reloads it, builds training samples with
#    prepare_data and runs a forward pass of an untrained AcousticEnergyModel
#    (shape check only: no checkpoints are released and no training is done).
#
# Outputs (PNG, BSON) go to $WAVES_OUT, or to a fresh temporary directory.
using Test
using Waves
using Flux
using ReinforcementLearning
using CairoMakie

# Waves calls Flux.device(x) (with Flux 0.13 this is CUDA.device, re-exported by Flux)
# and compares the result with Val{:cpu}() to decide whether to move freshly sampled
# arrays to the GPU.  CUDA.jl only has methods for GPU arrays, so on a CPU-only host
# the call is a MethodError; add the CPU method the code expects.
Flux.CUDA.device(::Array) = Val{:cpu}()

envint(name, default) = parse(Int, get(ENV, name, string(default)))

const GRID = envint("WAVES_GRID", 700)
const ACTIONS = envint("WAVES_ACTIONS", 4)
const STEPS = envint("WAVES_STEPS", 100)
const OUT = let p = get(ENV, "WAVES_OUT", "")
    isempty(p) ? mktempdir() : mkpath(p)
end

failures = String[]
function check(cond::Bool, msg::String)
    println(cond ? "[demo] ok:   " : "[demo] FAIL: ", msg)
    cond || push!(failures, msg)
    return cond
end

println("[demo] Julia $(VERSION), threads $(Threads.nthreads()), grid $(GRID)x$(GRID), ",
        "$(ACTIONS) actions x $(STEPS) steps, output $(OUT)")

## 1. upstream unit test.  Its exp(x) case compares the *absolute* derivative error
## with dx on x in [-25, 25], where exp(x) reaches 7e10, so it fails for any
## Float32 finite-difference operator; it is reported, and the same case is
## re-checked with a relative error bound.
println("[demo] running upstream test/operators.jl")
upstream_ok = try
    include(joinpath(@__DIR__, "..", "test", "operators.jl"))
    true
catch err
    println("[demo] upstream test/operators.jl: ", sprint(showerror, err))
    false
end
println("[demo] upstream test/operators.jl: ", upstream_ok ? "all passed" :
        "failed (x^2 and sin cases pass; exp case uses an absolute tolerance, see above)")
let dim = OneDim(25.0f0, 1024)
    grad = build_gradient(dim)
    y = exp.(dim.x)
    rel = maximum(abs.(grad * y .- y) ./ y)
    println("[demo] gradient of exp(x): max relative error $(rel), dx $(get_dx(dim))")
    check(rel < get_dx(dim), "gradient operator on exp(x) within relative tolerance dx")
end

## 2. environment from scripts/data.jl (M = 1 position-adjustable scatterer)
function build_env(; c_scatterer::Float32 = 3 * AIR, actions::Int = ACTIONS)
    dim = TwoDim(15.0f0, GRID)
    μ = [-10.0f0 0.0f0]
    r = [1.0f0]
    c = [c_scatterer]
    low = AdjustablePositionScatterers(Cylinders([-8.0f0 -8.0f0], r, c))
    high = AdjustablePositionScatterers(Cylinders([8.0f0 8.0f0], r, c))
    return WaveEnv(dim;
        design_space = DesignSpace(low, high),
        source = RandomPosGaussianSource(build_grid(dim), μ, μ, [0.3f0], [1.0f0], 1000.0f0),
        integration_steps = STEPS,
        actions = actions)
end

env = build_env()
policy = RandomDesignPolicy(action_space(env))
println("[demo] generating one random-policy episode")
t0 = time()
ep = generate_episode!(policy, env)
elapsed = time() - t0
sig = vcat(ep.y...)                       # (ACTIONS * (STEPS + 1)) x 3: total, incident, scattered
tot, inc, sc = sig[:, 1], sig[:, 2], sig[:, 3]
println("[demo] episode: $(length(ep)) actions, $(ACTIONS * STEPS) RK4 steps in $(round(elapsed, digits = 1)) s")
println("[demo] final scatterer position: ", vec(env.design.cylinders.pos))
println("[demo] energy at end: total=$(tot[end]) incident=$(inc[end]) scattered=$(sc[end])")

check(all(isfinite, sig), "all energy signals finite")
check(all(sig .>= 0), "energies non-negative")
check(inc[end] > 0 && inc[end] > inc[1], "source injects incident energy")

## 3. controlled scattering checks: scatterer held in the beam at (-7, 0)
function scattered_energy(c_scatterer::Float32)
    e = build_env(; c_scatterer, actions = 3)
    RLBase.reset!(e)
    cyl = e.design.cylinders
    e.design = AdjustablePositionScatterers(Cylinders([-7.0f0 0.0f0], cyl.r, cyl.c))
    zero_action = AdjustablePositionScatterers(Cylinders([0.0f0 0.0f0], cyl.r * 0, cyl.c * 0))
    u_tot = nothing
    while !is_terminated(e)
        _, _, u_tot, _ = e(zero_action)
    end
    return e.signal[end, 3], e.signal[end, 2], u_tot[:, :, end]
end
sc_hard, inc_hard, field = scattered_energy(3 * AIR)
sc_matched, inc_matched, _ = scattered_energy(WATER)
println("[demo] scatterer at (-7,0), c=3*AIR: scattered=$(sc_hard) (incident $(inc_hard))")
println("[demo] scatterer at (-7,0), c=WATER: scattered=$(sc_matched) (incident $(inc_matched))")
check(sc_hard > 1f-3 * inc_hard, "scatterer with c = 3*AIR produces scattered energy")
check(sc_matched <= 1f-6 * inc_matched, "sound-speed-matched scatterer produces no scattered energy")

## 4. episode I/O, training-sample preparation and untrained model forward pass
path = joinpath(OUT, "episode1.bson")
save(ep, path)
ep2 = Episode(path = path)
check(length(ep2) == length(ep) && ep2.y == ep.y, "episode BSON save/load round trip")

horizon = max(1, min(2, ACTIONS - 2))
s, a, t, y, _ = prepare_data(ep2, horizon)
check(length(s) == ACTIONS - horizon, "prepare_data built $(length(s)) samples (horizon $(horizon))")

visualize(ep2; path = joinpath(OUT, "energy_signals.png"), horizon = horizon)
fig = Figure()
ax = Axis(fig[1, 1], aspect = 1.0f0, title = "Total field, scatterer at (-7, 0)")
dim = cpu(env.dim)
heatmap!(ax, dim.x, dim.y, field, colormap = :ice, colorrange = (-1.0f0, 1.0f0))
save(joinpath(OUT, "field.png"), fig)
check(isfile(joinpath(OUT, "energy_signals.png")) && isfile(joinpath(OUT, "field.png")), "PNG plots written")

model = AcousticEnergyModel(; env, latent_dim = OneDim(100.0f0, 1024), in_channels = 4,
    h_size = 64, nfreq = 50, pml_width = 10.0f0, pml_scale = 10000.0f0)
bs = Flux.batch.((s[1:1], a[1:1], t[1:1], y[1:1]))
y_hat = model(bs[1], bs[2], bs[3])
println("[demo] untrained AcousticEnergyModel output size $(size(y_hat)), target size $(size(bs[4]))")
check(size(y_hat) == size(bs[4]) && all(isfinite, y_hat), "AcousticEnergyModel forward pass matches target shape")

println("[demo] outputs: ", join(readdir(OUT), ", "))
if isempty(failures)
    println("[demo] RESULT: PASS")
else
    println("[demo] RESULT: FAIL (", join(failures, "; "), ")")
    exit(1)
end
