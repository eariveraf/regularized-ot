using FFTW
using Plots
using Distributions
using EllipticFunctions

"""
# Arguments
- Ns : tuple consisting of number of grid points along each direction
- Ls : tuple consisting of lengths of torus along each direction
- var : diffusivity of a Brownian motion on the torus
- t : time at endpoint

# Returns
- Khat : discrete fourier transform of the operator e^(tL),
where L is the infinitesimal generator of the Brownian motion,
on the flat torus (R/2piZ)^dim
"""
function construct_Khat(Ns, Ls, var, t)
    return [exp(
                -1/2 * var * t * sum(
                    ( (coords[ix] <= Nix÷2+1 ? coords[ix]-1 : coords[ix]-1-Nix) * 2*pi/Lix )^2
                    for (ix, (Nix, Lix)) in enumerate(zip(Ns,Ls)) 
                    )
                )
            for coords in CartesianIndices(Ns)]
end
apply_K(f, Khat) = real(ifft(Khat .* fft(f)))

function sinkhorn(rho0, rho1, Ns, Ls, var, num_iters)
    Khat = construct_Khat(Ns, Ls, var, 1)
    f = ones(Ns)
    g = ones(Ns)
    for _ in 1:num_iters
        f = rho0 ./ (apply_K(g, Khat))
        g = rho1 ./ (apply_K(f,Khat))
    end
    return f,g
end
make_grid(Ns, Ls) = [tuple(((coords[ix]-1)*Lix/Nix for (ix, (Nix, Lix)) in enumerate(zip(Ns,Ls)))...)
                     for coords in CartesianIndices(Ns)]

function calc_densities(rho0, rho1, Ns, Ls, var, num_iters, num_times)
    Khat_full = construct_Khat(Ns, Ls, var, 1)
    f,g = sinkhorn(rho0, rho1, Ns, Ls, var, num_iters)
    rhots = zeros(Ns..., num_times)
    for (ix, t) in enumerate(range(0,1,num_times))
        Khat_forward = Khat_full .^ t
        Khat_backward = Khat_full .^ (1-t)
        density = apply_K(f, Khat_forward) .* apply_K(g, Khat_backward)
        rhots[fill(:,ndims(rhots)-1)...,ix] = density
    end
    return rhots
end

function sample_dgauss(mu, sigma)
    gaussian = Normal(mu, sigma)
    f(x) = exp(-(x-mu)^2/(2*sigma^2))/(sigma<=1/sqrt(2*pi) ? 1 : sqrt(2*pi)*sigma)
    g(x) = cdf(gaussian, x+.5) - cdf(gaussian, x-.5)
    M = f(round(mu))/g(round(mu))
    while true
        proposal = round(rand(gaussian))
        uniform = rand()
        ratio = f(proposal)/g(proposal)
        if ratio >= M * uniform
            return proposal
        end
    end
end

function bb_circ(source, sink, L, sigma, num_times)
    winding = sample_dgauss((source-sink)/L, sigma/L)
    gaussian = Normal(0, sigma/sqrt(num_times-1))
    increments = [rand(gaussian) for _ in 1:num_times-1]
    bm = [0; cumsum(increments)]
    times = range(0,1,num_times)
    bridge = bm - times.*bm[end] + times*(sink-source+L*winding) .+ source
    return mod.(bridge,L)
end

function bb_trous(source, sink, Ls, sigma, num_times)
    components = [bb_circ(sourcei,sinki,Li,sigma,num_times) 
            for (sourcei, sinki, Li) in zip(source, sink, Ls)]
    return collect(zip(components...))
end

p(x,y,Ls,var) = prod(real(jtheta3(pi*(yi-xi)/Li,exp(-2*pi^2*var/Li^2)))/Li
                    for (Li,xi,yi) in zip(Ls,x,y))
transition_density(Ns, Ls, var, x) = map(y -> p(x, y, Ls, var), make_grid(Ns, Ls))

function sample_distr(rho, grid)
    rho /= sum(rho)
    flat_rho = vec(rho)
    distr = Categorical(flat_rho)
    index = rand(distr)
    return grid[CartesianIndices(grid)[index]]
end
function sample_pistar(rho0, rho1, Ns, Ls, var, num_iters, grid)
    _,g = sinkhorn(rho0, rho1, Ns, Ls, var, num_iters)
    x_sample = sample_distr(rho0, grid)
    px = transition_density(Ns,Ls,var,x_sample)
    pi_cond = px .* g
    pi_cond /= sum(pi_cond)
    y_sample = sample_distr(pi_cond, grid)
    return x_sample, y_sample
end

Ns = (100, 100)
Ls = (2*pi, 2*pi)
grid = make_grid(Ns, Ls)
# rho0 = exp.(-5 * (x -> sum((min(xi, Li-xi))^2 for (xi,Li) in zip(x,Ls))).(grid))
rho0 = exp.(-5 * (x -> (x[1]-pi/2)^2+(x[2]-pi)^2).(grid)) + exp.(-5 * (x -> (x[1]-pi/2)^2+(min(x[2], 2*pi-x[2]))^2).(grid))
rho0 /= sum(rho0) * prod(Li/Ni for (Li, Ni) in zip(Ls, Ns))
# rho1 = exp.(-5 * (x -> sum((xi-Li/2)^2 for (xi,Li) in zip(x,Ls))).(grid))
rho1 = exp.(-5 * (x -> (x[1]-3*pi/2)^2+(x[2]-pi/2)^2).(grid)) + exp.(-5 * (x -> (x[1]-3*pi/2)^2+(x[2]-3*pi/2)^2).(grid))
rho1 /= sum(rho1) * prod(Li/Ni for (Li, Ni) in zip(Ls, Ns))
xs = range(0, Ls[1]-Ls[1]/Ns[1], Ns[1])
ys = range(0, Ls[2]-Ls[2]/Ns[2], Ns[2])
num_times = 21
num_iters = 59
var = 1/4
rhots = calc_densities(rho0, rho1, Ns, Ls, var, num_iters, num_times)
p1,p2 = sample_pistar(rho0, rho1, Ns, Ls, var, num_iters, grid)
bridge = bb_trous(p1,p2,Ls,sqrt(var),num_times)
bridge_xs = [x for (x,_) in bridge]
bridge_ys = [y for (_,y) in bridge]
p1,p2 = sample_pistar(rho0, rho1, Ns, Ls, var, num_iters, grid)
bridge2 = bb_trous(p1,p2,Ls,sqrt(var),num_times)
bridge_xs2 = [x for (x,_) in bridge2]
bridge_ys2 = [y for (_,y) in bridge2]
p1,p2 = sample_pistar(rho0, rho1, Ns, Ls, var, num_iters, grid)
bridge3 = bb_trous(p1,p2,Ls,sqrt(var),num_times)
bridge_xs3 = [x for (x,_) in bridge3]
bridge_ys3 = [y for (_,y) in bridge3]


anim = @animate for (ix, t) in enumerate(range(0,1,num_times))
    heatmap(xs, ys, rhots[fill(:,ndims(rhots)-1)...,ix]', 
            c=:viridis, xlabel="x", ylabel="y", 
            title="t = $t", clims=(0, maximum(rhots)))
    scatter!(bridge_xs[1:ix], bridge_ys[1:ix], color=:red, marker=:circle, markersize=4, legend=false)
    scatter!(bridge_xs2[1:ix], bridge_ys2[1:ix], color=:blue, marker=:circle, markersize=4, legend=false)
    scatter!(bridge_xs3[1:ix], bridge_ys3[1:ix], color=:green, marker=:circle, markersize=4, legend=false)
end
gif(anim, "rho_animation.gif", fps=5)