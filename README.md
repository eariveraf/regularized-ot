# Schrödinger Bridges on the Flat Torus

A Julia simulation of the time marginals and three sample trajectories of a Schrödinger bridge, which arises as an entropic regularization of optimal transport.

![Density evolving on the flat torus with three sample paths](rho_animation.gif)

## The Schrödinger problem

On the flat torus $\mathbb{T}^2 = (\mathbb{R}/2\pi\mathbb{Z})^2$, let $K_t = e^{(\sigma^2/2)t\Delta}$ denote the heat semigroup and $p_t(x,y)$ the heat kernel. The simulation uses $\sigma^2 = 1/4$.

Let $R$ be the law of Brownian motion on $\mathbb{T}^2$ with generator $\frac{\sigma^2}{2}\Delta$, started from the uniform distribution. Given probability densities $\rho_0$ and $\rho_1$ on $\mathbb{T}^2$, the **dynamic Schrödinger problem** is

$$
\min_{P:\,P_0=\rho_0,\;P_1=\rho_1} H(P\mid\mid R).
$$

Here $P_t$ denotes the marginal density of $P$ at time $t$, $H$ is the relative entropy, and the minimum is over probability measures on $C([0,1],\mathbb{T}^2)$. The minimizing law is called the Schrödinger bridge. As $\sigma\to0$, this converges weakly to the dynamical optimal transport plan, which is the solution of the **dynamic optimal transport problem** with quadratic cost. 

For background on the Schrödinger problem, see Christian Léonard’s [*A survey of the Schrödinger problem and some of its connections with optimal transport*](https://arxiv.org/pdf/1308.0215) (2014).

## How it works

We find by Sinkhorn iterations $f$ and $g$ that approximately satisfy the Schrödinger system

$$
f K_1 g = \rho_0, \qquad g K_1 f = \rho_1.
$$

These functions determine the optimal coupling of $\rho_0$ and $\rho_1$ (which is not explicitly constructed in the code):

$$
\pi^*(dx\,dy) = f(x)\,p_1(x,y)\,g(y)\,dx\,dy.
$$

We solve the heat equation forward from $f$ at time zero and backward from $g$ at time one using the fast Fourier transform (FFT). The marginal density at time $t$ is then

$$
\rho_t = (K_t f)(K_{1-t}g).
$$

For each of the three trajectories, we sample the endpoints from $\pi^*$ and then sample a Brownian bridge between them. Given the endpoints, the winding number in each coordinate follows a discrete Gaussian distribution. We sample it by rejection sampling, using a rounded Gaussian proposal.

## Run the simulation

With Julia installed, run these commands from the repository directory.

```sh
julia --project=. -e 'using Pkg; Pkg.add(["FFTW", "Plots", "Distributions", "EllipticFunctions"])'
julia --project=. RegularizedOT.jl
```

The script overwrites `rho_animation.gif` in the current directory. The three paths are freshly sampled on each run.
