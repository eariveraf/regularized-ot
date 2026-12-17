# Schrödinger Bridges on the Flat Torus

A Julia simulation of a Schrödinger bridge, which arises from an entropic regularization of optimal transport. The heatmap shows the entropic interpolation between two probability densities. The colored dots trace three Brownian bridges.

![Density evolving on the flat torus with three sample paths](rho_animation.gif)

## How it works

On the flat torus $\mathbb{T}^2 = (\mathbb{R}/2\pi\mathbb{Z})^2$, let $P_t$ denote the heat semigroup. The Sinkhorn iteration finds scaling functions $f$ and $g$ that approximately satisfy

$$
f P_1 g = \rho_0, \qquad g P_1 f = \rho_1.
$$

The script uses Fourier transforms to evaluate the two heat flows. Their pointwise product gives the density at time $t$,

$$
\rho_t = (P_t f)(P_{1-t}g).
$$

For each colored path, the script samples a pair of endpoints from the optimal coupling and then samples a Brownian bridge between them, allowing for winding around the torus.

## Run the simulation

With Julia installed, run these commands from the repository directory.

```sh
julia --project=. -e 'using Pkg; Pkg.add(["FFTW", "Plots", "Distributions", "EllipticFunctions"])'
julia --project=. RegularizedOT.jl
```

The script overwrites `rho_animation.gif` in the current directory. The three paths are sampled afresh on each run.
