# Prepare the Julia environment of the Docker image from the upstream Project.toml.
#
# The upstream project has no Manifest.toml and no [compat] section, so a fresh
# resolve picks package versions far newer than the code (which needs the Flux 0.13
# API: Flux.Recur, Flux.CUDA re-export, ReinforcementLearning RLBase 0.10).  This
# script runs on a copy of the project inside the image: it drops dependencies that
# the package module never loads (GUI, notebook and dev tools, and the plotting/IO
# packages used only by the training/analysis scripts), adds [compat] bounds and
# instantiates with docker/Manifest.toml (the versions resolved for Julia 1.9 on
# 2026-12-16: Flux 0.13.4, CUDA 3.13.1, ReinforcementLearning 0.10.2, Metalhead 0.7.4,
# CairoMakie 0.11.11).
using Pkg, TOML

project = ARGS[1]
manifest = length(ARGS) >= 2 ? ARGS[2] : ""
file = joinpath(project, "Project.toml")
toml = TOML.parsefile(file)

unused = ["GLMakie", "IJulia", "Revise", "Plots", "Dagger", "DistributedArrays",
          "MAT", "Loess", "ReverseDiff", "Polynomials", "SharedArrays"]
foreach(n -> delete!(toml["deps"], n), unused)
toml["compat"] = Dict("julia" => "1.9", "Flux" => "0.13")
open(io -> TOML.print(io, toml; sorted = true), file, "w")

isempty(manifest) || cp(manifest, joinpath(project, "Manifest.toml"); force = true)

Pkg.Registry.add("General")
Pkg.activate(project)
Pkg.instantiate()
Pkg.precompile()
Pkg.status()
