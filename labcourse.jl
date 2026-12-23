### A Pluto.jl notebook ###
# v0.20.13

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ ac552774-8faa-11ef-257f-ad04db824377
using Unitful

# ╔═╡ 2c98922d-4d5f-421f-bd6b-58b420e7536b
using Plots

# ╔═╡ 2ebbb9e5-c7ec-41fb-8178-b306f97a1698
begin
	using Random
	using PlutoUI
	using LinearAlgebra
	using Distributions: Uniform, Bernoulli
end

# ╔═╡ efdd6d2d-2f5b-49a6-910b-098899bc59e3
md"""
# Exersice 1: Methods of solving ODE

Open this notebook in Pluto with Julia 1.10 or newer. On first open, Pluto resolves compatible package versions. Keep `resonance.dat` beside the notebook.
"""

# ╔═╡ 33699dc6-4d43-480f-905e-2674db611b22
md"""
### Simulation Parameters

#### Charge and Mass
**Charge**: ``q`` = $(@bind q_e Slider(-5.0:0.1:5.0, default=-1.0, show_value=true)) elementary charges

**Mass**: ``m`` = $(@bind m Slider([0.00051099895u"GeV/c^2"; 0.1u"GeV/c^2":0.1u"GeV/c^2":20.0u"GeV/c^2"], default=0.00051099895u"GeV/c^2", show_value=true))

**Relativistic propagation**: $(@bind relativistic CheckBox(default=false)) (required for Task 3; use nonrelativistic dynamics for Task 1 only when v ≪ c).

#### Electric Field

``E_x`` = $(@bind Ex Slider(0.0u"V/m":0.1u"V/m":10.0u"V/m", default=10.0u"V/m", show_value=true))

``E_y`` = $(@bind Ey Slider(0.0u"V/m":0.1u"V/m":10.0u"V/m", default=0.0u"V/m", show_value=true))

``E_z`` = $(@bind Ez Slider(0.0u"V/m":0.1u"V/m":10.0u"V/m", default=0.0u"V/m", show_value=true))

#### Magnetic Field

``B_x`` = $(@bind Bx Slider(0.0u"T":0.1u"T":10.0u"T", default=0.0u"T", show_value=true))

``B_y`` = $(@bind By Slider(0.0u"T":0.1u"T":10.0u"T", default=0.0u"T", show_value=true))

``B_z`` = $(@bind Bz Slider([0.0u"T"; 0.001u"T"; 0.1u"T":0.1u"T":10.0u"T"], default=0.001u"T", show_value=true))

#### Initial Conditions

``t_0`` = $(@bind t0 Slider(0.0u"ns":0.1u"ns":10.0u"ns", default=0.0u"ns", show_value=true))

``x_0`` = $(@bind x0 Slider(0.0u"m":0.1u"m":10.0u"m", default=0.0u"m", show_value=true))

``y_0`` = $(@bind y0 Slider(0.0u"m":0.1u"m":10.0u"m", default=0.0u"m", show_value=true))

``z_0`` = $(@bind z0 Slider(0.0u"m":0.1u"m":10.0u"m", default=0.0u"m", show_value=true))

``p_{x_0}`` = $(@bind px0 Slider(0.0u"GeV/c":0.1u"GeV/c":10.0u"GeV/c", default=0.0u"GeV/c", show_value=true))

``p_{y_0}`` = $(@bind py0 Slider(0.0u"GeV/c":0.1u"GeV/c":10.0u"GeV/c", default=0.0u"GeV/c", show_value=true))

``p_{z_0}`` = $(@bind pz0 Slider(0.0u"GeV/c":0.1u"GeV/c":10.0u"GeV/c", default=0.0u"GeV/c", show_value=true))

#### Simulation Time and Time Step
``t_{\text{max}}`` = $(@bind tmax Slider(0.0u"ns":1.0u"ns":500.0u"ns", default=10.0u"ns", show_value=true))

``Δt`` = $(@bind dt Slider(0.01u"ns":0.01u"ns":1.0u"ns", default=0.01u"ns", show_value=true))
"""

# ╔═╡ cc9d7ea9-91ce-472c-abfe-a67d8d55403e
begin
	const GeV_to_J = 1.60218e-10u"J/GeV"
	const c = 299792458.0u"m/s"
	const c_1 = 1.0u"c"
end

# ╔═╡ 0aee2d4a-42fb-4569-b199-d7535d811baa
# Equations of motion

function eom(r, par)
    # Unpack the variables from the state vector u
    # r = [t, x, y, z, E, px, py, pz]
    t, x, y, z = r[1], r[2], r[3], r[4]
    En, px, py, pz = r[5], r[6], r[7], r[8]

    # Unpack parameters
    q, m_GeV, E, B = par

    m = m_GeV * GeV_to_J * c_1^2 / c^2
    px_si = px * GeV_to_J * c_1 / c
    py_si = py * GeV_to_J * c_1 / c
    pz_si = pz * GeV_to_J * c_1 / c

    # Recompute the mass-shell energy at every integration stage.
    m > zero(m) || throw(ArgumentError("Mass must be positive"))
    energy_si = sqrt((px_si^2 + py_si^2 + pz_si^2)*c^2 + m^2*c^4)
    use_relativistic = length(par) > 4 ? par[5] : false
    vx = use_relativistic ? px_si*c^2 / energy_si : px_si / m
    vy = use_relativistic ? py_si*c^2 / energy_si : py_si / m
    vz = use_relativistic ? pz_si*c^2 / energy_si : pz_si / m
    !use_relativistic && vx^2 + vy^2 + vz^2 >= c^2 &&
        throw(ArgumentError("Nonrelativistic velocity reaches c; enable relativistic propagation"))
    Ex, Ey, Ez = E[1], E[2], E[3]
    Bx, By, Bz = B[1], B[2], B[3]

    # Lorentz force in SI units (momentum derivatives) using F = q * (E + v × B)
    dpx = q * (Ex + vy * Bz - vz * By)
    dpy = q * (Ey + vz * Bx - vx * Bz)
    dpz = q * (Ez + vx * By - vy * Bx)

    # Convert the force back to GeV/c for updating momentum
    dpx_GeV = dpx / (GeV_to_J * c_1 / c)
    dpy_GeV = dpy / (GeV_to_J * c_1 / c)
    dpz_GeV = dpz / (GeV_to_J * c_1 / c)


    # Return derivatives: [dt/dt, dx/dt, dy/dt, dz/dt, dEn/dt, dpx/dt, dpy/dt, dpz/dt]
    return [1.0u"s/s", vx, vy, vz, uconvert(u"GeV/s", q*(Ex*vx + Ey*vy + Ez*vz)), dpx_GeV, dpy_GeV, dpz_GeV]
end

# ╔═╡ 096a3b73-bdce-4a38-9ce0-bb186601c2e4
# To keep state vector in the right dimension
function dimensions(r)
	r[1] = uconvert(u"ns",    r[1])
	r[2] = uconvert(u"m",     r[2])
	r[3] = uconvert(u"m",     r[3])
	r[4] = uconvert(u"m",     r[4])
	r[5] = uconvert(u"GeV",   r[5])
	r[6] = uconvert(u"GeV/c", r[6])
	r[7] = uconvert(u"GeV/c", r[7])
	r[8] = uconvert(u"GeV/c", r[8])
    return r
end

# ╔═╡ 884fc9f1-139a-49c4-bb0e-735715db0e84
# Euler method
function euler(f, r0, par, tmax, dt)
    dt > zero(dt) || throw(ArgumentError("Time step must be positive"))
    tmax >= r0[1] || throw(ArgumentError("Final time must not precede initial time"))
    ts = (r0[1]+dt):dt:tmax  # Time steps
    n = length(ts)   # Number of steps
    r = copy(r0)     # Initial condition
    rs = []          # To store the trajectory
	m = par[2]

    # Iterate through each time step
    for t in ts
        dimensions(r)
    	push!(rs, copy(r))

        ### Calculate all parameters of the state array (Hint: use broadcasting)
        r = r .+ f(r, par) .* dt
        
    end

	dimensions(r)
    push!(rs, copy(r))
    return rs
end

# ╔═╡ 4173869b-55f8-458f-8789-af44d022ebfd
# Predictor-corrector method
function predictor_corrector(f, r0, par, tmax, dt)
    dt > zero(dt) || throw(ArgumentError("Time step must be positive"))
    tmax >= r0[1] || throw(ArgumentError("Final time must not precede initial time"))
    ts = (r0[1]+dt):dt:tmax  # Time steps
    n = length(ts)   # Number of steps
    r = copy(r0)     # Initial condition
    rs = []          # To store the trajectory
	m = par[2]

    # Iterate through each time step
    for t in ts
        dimensions(r)
   		push!(rs, copy(r))

		r_pred = r .+ dt * f(r, par)

        ### Calculate all parameters of the state array (Hint: use broadcasting)
        r= r+ 0.5* dt*(f(r,par)+ f(r_pred,par))
    end

	dimensions(r)
    push!(rs, copy(r))
    return rs
end

# ╔═╡ acf9c865-02a4-488c-b0b2-11c9adbe4f83
# Runge-Kutta (RK4) method
function runge_kutta_4(f, r0, par, tmax, dt)
    dt > zero(dt) || throw(ArgumentError("Time step must be positive"))
    tmax >= r0[1] || throw(ArgumentError("Final time must not precede initial time"))
    ts = (r0[1]+dt):dt:tmax  # Time steps
    n = length(ts)   # Number of steps
    r = copy(r0)     # Initial condition
    rs = []          # To store the trajectory
	m = par[2]

    # Iterate through each time step
    for t in ts
		dimensions(r)
        push!(rs, copy(r))

        k1 = dt * f(r, par)
        k2 = dt * f(r .+ 0.5 .* k1, par)
        k3 = dt * f(r .+ 0.5 .* k2, par)
        k4 = dt * f(r .+ k3, par)

       ### Calculate all parameters of the state array (Hint: use broadcasting, examplle of it is already in this function)
        r=r+ 1/6 * (k1+2*k2+2*k3+k4)
    end

	dimensions(r)
    push!(rs, copy(r))
    return rs
end

# ╔═╡ 01ffa2e0-d25d-4694-aed7-537b4535e1ab
begin
	E = [Ex, Ey, Ez]
	B = [Bx, By, Bz]
	e = 1.60217663e-19u"C"
	q = q_e*e
	par = [q, m, E, B, relativistic]
	
	# Define the initial conditions
	r0 = [t0, x0, y0, z0, 0.0u"GeV", px0, py0, pz0] # (t,x,y,z,En,px,py,pz)
	r0[5] = relativistic ? sqrt(c_1^2*(r0[6]^2 + r0[7]^2 + r0[8]^2) + c_1^4*m^2) : m*c_1^2 + (r0[6]^2 + r0[7]^2 + r0[8]^2)/(2m)
end

# ╔═╡ 224af2f9-e334-4289-8890-46393cc193bc
begin
	rs_rk = runge_kutta_4(eom, r0, par, tmax, dt)
	rs_eu = euler(eom, r0, par, tmax, dt)
	rs_pc = predictor_corrector(eom, r0, par, tmax, dt)
end

# ╔═╡ 96002c68-50b6-409b-ad31-c2a7967414b0
[r[1] for r in rs_rk] ### E.g. to access the array of time steps

# ╔═╡ fdb4435f-39e5-4608-bc8d-69bbc6399f1c
### Plot trajectory of the particle: x(t), y(t), z(t), (x,y)(t), x,y(z)
begin
	plot([r[1] for r in rs_rk], [r[4] for r in rs_rk], label= "Runge-Kutta (RK4)")
	plot!([r[1] for r in rs_eu], [r[4] for r in rs_eu], label= "Euler method" )
	plot!([r[1] for r in rs_pc], [r[4] for r in rs_pc], label= "predictor corrector method")
	title!("z(t)")
	xlabel!("z")
	ylabel!("t")
	#savefig("z(t)")
end

# ╔═╡ 55ba1fd6-b604-4ce4-bcf7-b1c17581c019


# ╔═╡ 5dcc4304-2ded-4adb-a1dc-ff5163735f56
### Plot En(t): energy is conserved for E = 0; otherwise check ΔEn = q E ⋅ Δr for constant E.
begin
	En_mom_rk = [sqrt((r[6]^2 + r[7]^2 + r[8]^2) * c^2 + m^2 * c^4) for r in rs_rk]
	En_mom_eu = [sqrt((r[6]^2 + r[7]^2 + r[8]^2) * c^2 + m^2 * c^4) for r in rs_eu]
	En_mom_pc = [sqrt((r[6]^2 + r[7]^2 + r[8]^2) * c^2 + m^2 * c^4) for r in rs_pc]
end

# ╔═╡ 3b5cbccf-5069-4a25-8738-250510acf9e2


# ╔═╡ 86e3f1f4-8e36-442d-86e3-5d8cec6ef0c5


# ╔═╡ c842b0b9-e334-4c2f-99f4-e5f9267bb200
### Compare with energy calculated from momentum (relativistic mass shell or nonrelativistic kinetic energy).

begin
    plot([r[1] for r in rs_rk], [r[5] for r in rs_rk], label="En(t) from DGL RK4 ")
    plot!([r[1] for r in rs_rk], En_mom_rk, linestyle=:dash, label="En(t) from momentum RK4")
	plot!([r[1] for r in rs_eu], [r[5] for r in rs_eu], label="En(t) from DGL Euler ")
	plot!([r[1] for r in rs_eu], En_mom_eu, linestyle=:dash, label="En(t) from momentum Euler")
	plot!([r[1] for r in rs_pc], [r[5] for r in rs_eu], label="En(t) from DGL pC ")
	plot!([r[1] for r in rs_pc], En_mom_pc, linestyle=:dash, label="En(t) from momentum pc")
	xlabel!("t")
	ylabel!("energy")
	#savefig("energy")
end
### Repeat this for all three methods and compare trajectories.

# ╔═╡ 42f9c697-6460-4b90-a372-913876997229


# ╔═╡ 042212eb-684d-446b-9785-3c127ad9f732
md"""
# Exersice 2: MC Simulation of the resonance mass
"""

# ╔═╡ 39481270-26dc-4eb3-9fd1-d83ac1f4bf03
begin
	file_path = joinpath(@__DIR__, "resonance.dat")
	data = open(file_path) do io
		split(readline(io)) == ["x", "y"] ||
			throw(ArgumentError("Expected columns x (bin centre) and y (count) in resonance.dat"))
		x = Float64[]
		y = Int[]
		for line in eachline(io)
			isempty(strip(line)) && continue
			fields = split(line)
			length(fields) == 2 || throw(ArgumentError("Expected two columns in resonance.dat: $line"))
			push!(x, parse(Float64, fields[1]))
			push!(y, parse(Int, fields[2]))
		end
		(; x, y)
	end
end

# ╔═╡ ddefd433-a462-4fd9-807f-8e3a45cf07f5
begin
	bin_positions = data.x
	bin_contents = data.y
	bin_width = bin_positions[2] - bin_positions[1]
	bin_edges = [bin_positions .- bin_width/2; bin_positions[end] + bin_width/2]
end

# ╔═╡ 01e2eca6-ae5c-4bf1-a22a-cea64b869d9b
num_samples = 10000

# ╔═╡ 5d352f88-8d33-4d0d-ad57-9bbb99773831
begin
	pdf = histogram(bin_positions, weights=bin_contents, bins=bin_edges, xlabel="Mass (MeV/c²)", ylabel="Candidates", title="Histogram of Resonance Data", legend=false)
	#savefig("data_hist")
end

# ╔═╡ 7df5fae0-614e-4c36-a073-680e7aaec332
begin
	cdf_values = cumsum(bin_contents) / sum(bin_contents)
	cdf = plot(bin_edges, [0.0; cdf_values], xlabel="Mass (MeV/c²)", ylabel="Cumulative probability", title="CDF of Resonance Data", legend=false) # uniform density within each bin
	#savefig("data_cdf")
end

# ╔═╡ 459b7567-d5fc-464d-9561-3c5141469df9
# Hit and miss method

function hit_and_miss_sampling(bin_contents, bin_positions, num_samples)	
	max_bin_content = maximum(bin_contents)
	accepted_samples_hm = zeros(lastindex(bin_positions))
	for i in 1:num_samples
		random_x = rand(eachindex(bin_positions)) # include the last bin
		random_y = rand() * max_bin_content
		
    	### Position of hit is already set by (random_x,random_y), implement check whether it ahould be accepted or not
		if random_y <= bin_contents[random_x]
			accepted_samples_hm[random_x] += 1
		end
	end
	return accepted_samples_hm
end

# ╔═╡ 3567a205-65fb-4a28-a4f1-4334587e510d
begin
    accepted_samples_hm = hit_and_miss_sampling(bin_contents, bin_positions, num_samples)
    
    ### Plot histogram with the simulated sample
    # Berechne die Breite eines Bins (z. B. 5.0 statt 1)
    breite = bin_positions[2] - bin_positions[1]
    
    bar(bin_positions, accepted_samples_hm, bar_width=breite, legend=false)
    title!("Hit-and-Miss Sampling")
    xlabel!("Mass (MeV/c²)")
    ylabel!("Accepted samples")
    
    #savefig("hm_hist_10")
end

# ╔═╡ 93a82374-9227-401e-b875-c453e08ddafa
# Inverse CDF method

function inverse_cdf_sampling(cdf_values, bin_positions, num_samples)
	# Draw u in (0, 1); zero-probability bins are then skipped.
	accepted_samples_inv = zeros(lastindex(bin_positions))
	for i in 1:num_samples
		### Implement sampling of random variable u which is needed for inverse CDF method
		u= rand()
        u = max(u, nextfloat(0.0))
        accepted_samples_inv[findfirst(>=(u), cdf_values)] += 1
	end
	return accepted_samples_inv
end

# ╔═╡ d339e66c-6c43-46fd-af99-dc7a8eb6520d
begin
	accepted_samples_inv = inverse_cdf_sampling(cdf_values, bin_positions, num_samples)
	### Plot histogram with the simulated sample
	bar(bin_positions, accepted_samples_inv, bar_width=breite, legend=false)
	title!("Histogram of inverse transform sampling")
    xlabel!("Mass (MeV/c²)")
    ylabel!("Accepted samples")
	#savefig("inv_hist_10")
end

# ╔═╡ 656ad6f0-245d-4b19-900c-1cde79359476


# ╔═╡ b85856c4-b722-4f0c-a3f3-7566938173da
# Function to simulate mass of the resonance based on inverse CDF

function sample_values(cdf_values, bin_positions, events)
	values = []
	for i in 1:events
		u = max(rand(), nextfloat(0.0))
        k = findfirst(>=(u), cdf_values)
        previous = k == 1 ? 0.0 : cdf_values[k-1]
        probability = cdf_values[k] - previous
        width = bin_positions[2] - bin_positions[1]
        push!(values, bin_positions[k] - width/2 + width*(u - previous)/probability)
	end
	return values
end

# ╔═╡ 1b9921eb-746b-4fdf-b5e2-f83c87c989e5
function chi2(sample, data)
	
    if length(sample) != length(data)
        throw(ArgumentError("Histograms must have the same number of bins"))
    end
	
    N = sum(sample)
    N > 0 || throw(ArgumentError("No accepted events"))
    expected = N .* data ./ sum(data) # data is a fixed target histogram
    positive = expected .> 0
    any(sample[.!positive] .> 0) && return Inf
    # Pearson statistic; nominal ndf = count(positive) - 1. Sparse expected counts
    # require simulation calibration. An unweighted squared distance is not chi2.
    chi2_values = (sample[positive] - expected[positive]).^2 ./ expected[positive]
    sum(chi2_values)
end

# ╔═╡ b0b544b1-e26c-49d8-87cf-1002142534c7
chi2_hm = chi2(accepted_samples_hm, bin_contents) #error("TODO: Calculate chi2 of Hit and miss method")

# ╔═╡ 7c274fb6-ccfe-484e-9c5b-321225186cb6
chi2_inv = chi2(accepted_samples_inv, bin_contents) #error("TODO: Calculate chi2 of Inverse CDF method")

# ╔═╡ d2c1d638-f2c1-4834-9235-a9d55dbaa866
function efficiency(num_samples, sample)
	### Implement calculation of efficiency
	sample/num_samples
end

# ╔═╡ 6bb3a02f-4882-4626-9417-f3aa07521eb6
eff_hm = efficiency(num_samples,sum(accepted_samples_hm))#error("TODO: Calculate efficiency of Hit and miss method")

# ╔═╡ 9431493e-8a10-4af6-904b-c1a03625932c
eff_inv = efficiency(num_samples,sum(accepted_samples_inv)) #error("TODO: Calculate efficiency of Inverse CDF method")

# ╔═╡ 33074b6a-c172-4544-a575-0649e7664632
### Compare performances of the two methods
begin
	Ns = [10, 1000, 10000]
	ndf = count(bin_contents .> 0) - 1

	# Kurzer Warmup, damit Julia-Kompilierzeit nicht mitgemessen wird
	hit_and_miss_sampling(bin_contents, bin_positions, 10)
	inverse_cdf_sampling(cdf_values, bin_positions, 10)

	for N in Ns
		t_hm  = @elapsed s_hm  = hit_and_miss_sampling(bin_contents, bin_positions, N)
		t_inv = @elapsed s_inv = inverse_cdf_sampling(cdf_values, bin_positions, N)

		eff_hm  = efficiency(N, sum(s_hm))
		eff_inv = efficiency(N, sum(s_inv))

		c2_hm  = sum(s_hm) > 0 ? chi2(s_hm, bin_contents) : NaN
		c2_inv = chi2(s_inv, bin_contents)

		println("N = $N:")
		println("  Hit & Miss : eff = $(round(eff_hm, digits=3)), chi2 = $(round(c2_hm, digits=2)) (chi2/ndf = $(round(c2_hm/ndf, digits=2))), Zeit = $(round(t_hm*1e6, digits=1)) µs")
		println("  Inverse CDF: eff = $(round(eff_inv, digits=3)), chi2 = $(round(c2_inv, digits=2)) (chi2/ndf = $(round(c2_inv/ndf, digits=2))), Zeit = $(round(t_inv*1e6, digits=1)) µs")
	end
end


# ╔═╡ a86ea674-31a0-4285-9d33-84ffbdedeabd
md"""
# Exersice 3: Simulation of $J/\psi\rightarrow\mu^{+}\mu^{-}$ decay and reconstruction of muons momenta
"""

# ╔═╡ 2e8ccf97-d9f8-4683-8ad6-c9e2cdbbf80c
# Function to compute 4-momentum vector with angles, momentum and mass
function four_momentum(m, p, cos_theta, phi)
    theta = acos(cos_theta)
    
    px = p * sin(theta) * cos(phi)
    py = p * sin(theta) * sin(phi)
    pz = p * cos(theta)
    E = sqrt(c_1^2*p^2 + c_1^4*m^2)
    
    # Return the 4-momentum vector
    return E, px, py, pz
end

# ╔═╡ a69583de-164d-40c3-9562-134cdd19f6c5
# Function to get  angles based on the momentum components
function angles(px, py, pz)
    # Step 1: Compute the total momentum magnitude p
    p = sqrt(px^2 + py^2 + pz^2)
    
    # Step 2: Compute cos(theta) = pz / p
    cos_theta = pz / p
    
    # Step 3: Compute phi = atan2(py, px) (azimuthal angle in radians)
    phi = atan(py, px)
    
    # Return cos(theta) and phi
    return cos_theta, phi
end

# ╔═╡ 2467d8b6-0619-490f-baa2-da6a0fc8e99e
# Function to calculate the momentum of the particle based on the circular trajectory in magnetic field given by two state vectors
function momentum_from_circle(point1, point2, q, B)
    iszero(norm(B)) && throw(ArgumentError("Magnetic field must be nonzero"))
    iszero(q) && throw(ArgumentError("Charge must be nonzero"))
    # Use a positive interval shorter than half a gyroperiod (minor arc).
    t1, x1, y1, z1, E1, px1, py1, pz1 = point1
    t2, x2, y2, z2, E2, px2, py2, pz2 = point2
	
    r1 = [x1, y1, z1]
    r2 = [x2, y2, z2]
    p1 = [px1, py1, pz1]
    p2 = [px2, py2, pz2]

	# Projection of the momenta on the plane that is perpendicular to the magnetic field
    B_e = B / norm(B)
	p1_par = dot(p1, B_e) * B_e
    p2_par = dot(p2, B_e) * B_e
    p1_perp = p1 - p1_par
    p2_perp = p2 - p2_par

	# Calculation of the distance between points in the plane that is perpendicular to the magnetic field
	d = r2 - r1
	d_perp = d - dot(d, B_e) * B_e

    alpha = atan(norm(cross(p1_perp, p2_perp)), dot(p1_perp, p2_perp))
    0 < alpha < π || throw(ArgumentError("A nondegenerate minor arc is required"))
    R = norm(d_perp) / (2 * sin(alpha/2))
    p_perp = abs(q) * norm(B) * R
    # Optional helix: infer pitch from displacement, rather than true p_parallel.
    p_parallel = abs(q) * norm(B) * dot(d, B_e) / alpha
    p = uconvert(u"GeV/c", sqrt(p_parallel^2 + p_perp^2))

    return R, p
end

# ╔═╡ fff49acf-28ba-4ca4-8f47-e07dd32f446e
# Function to calculate a planar circle radius from positions AND tangent directions (p ⋅ B = 0)
function radius_of_circle(point1, point2)
    t1, x1, y1, z1, E1, px1, py1, pz1 = point1
    t2, x2, y2, z2, E2, px2, py2, pz2 = point2

    d = sqrt((x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2)

    p1 = [px1, py1, pz1]
    p2 = [px2, py2, pz2]

    p1_magnitude = norm(p1)
    p2_magnitude = norm(p2)

    alpha = atan(norm(cross(p1, p2)), dot(p1, p2))
    0 < alpha < π || throw(ArgumentError("A nondegenerate minor arc is required"))
    R = d / (2 * sin(alpha/2))

    return R
end

# ╔═╡ 66832ec3-d47c-4ac6-b5ad-f8625a03d5b5
# Function to compute momentum based on the radius of the circle through two points 
function momentum_from_radius(R, q, B)
	Bx, By, Bz = B
    B = sqrt(Bx^2 + By^2 + Bz^2)

    # Curvature determines the transverse momentum magnitude; total p for a planar track.
    p = uconvert(u"GeV/c", abs(q) * B * R)
	
    return p
end

# ╔═╡ 57ce7bb6-ad24-44e3-8a02-460078a3325e
const m_mu = 0.1057u"GeV/c^2"

# ╔═╡ dc286863-bf42-40e0-974b-e3f229dcf2d5
# Function to compute the momenta of two muons from the J/psi decay
function jpsi_to_mumu(m_jpsi, B=[0.0u"T", 1.0u"T", 0.0u"T"]; isotropic=false)
    E_mu = m_jpsi*c_1^2 / 2  # Energy is half the invariant mass of J/psi
    p_mu = sqrt(E_mu^2 - c_1^4*m_mu^2) / c_1
    cos_theta = isotropic ? rand(Uniform(-1.0, 1.0)) : 0.0 # polar angle relative to B; planar by default
    theta = acos(cos_theta)
    phi = rand(Uniform(-π, π))  # φ is uniformly sampled between -π and π
	
    iszero(norm(B)) && throw(ArgumentError("Magnetic field must be nonzero"))
    b = ustrip.(B / norm(B))
    axis = abs(b[1]) < 0.9 ? [1.0, 0.0, 0.0] : [0.0, 1.0, 0.0]
    e1 = normalize(cross(b, axis))
    e2 = cross(b, e1)
    px, py, pz = p_mu .* (sin(theta)*cos(phi).*e1 + sin(theta)*sin(phi).*e2 + cos_theta.*b)
    
    p1 = [uconvert(u"GeV", E_mu), uconvert(u"GeV/c", px), uconvert(u"GeV/c", py), uconvert(u"GeV/c", pz)]
    p2 = [uconvert(u"GeV", E_mu), uconvert(u"GeV/c", -px), uconvert(u"GeV/c", -py), uconvert(u"GeV/c", -pz)]
    
    charge_muon_1 = rand(Bernoulli(0.5)) == 1 ? 1 : -1 # Randomly assign sign of muon
    charge_muon_2 = -charge_muon_1  

    if charge_muon_1 == -1 # Always return nagatively charged muon first
        return p1, p2  
    else
        return p2, p1
    end
end

# ╔═╡ 3ba42e77-8b8e-49d7-9def-ad35a56bea19
# Function to compute the invariant mass of J/psi from two muon 4-momenta
function jpsi_from_mumu(p1, p2)
    
    E = p1[1] + p2[1]
    px = p1[2] + p2[2]
    py = p1[3] + p2[3]
    pz = p1[4] + p2[4]

    M_mumu = sqrt(E^2 - c_1^2*(px^2 + py^2 + pz^2)) / c_1^2
	
    return M_mumu
end

# ╔═╡ 5dd51551-9e65-417f-b180-8d48a6f83f56
# Simulation of the J/psi decay to two muons and reconstraction of J/psi based on tracks of muons in the magnetic field
begin
	Nevents = 10
	tmu0, xmu0, ymu0, zmu0 = 0.0u"ns", 0.0u"m", 0.0u"m", 0.0u"m"
	tmumax, dtmu = 1.0u"ns", 0.01u"ns"
	E_exp = [0.0u"V/m", 0.0u"V/m", 0.0u"V/m"]
	B_exp = [0.0u"T", 1.0u"T", 0.0u"T"]
	par_minus = [-e, m_mu, E_exp, B_exp, true]
	par_plus = [e, m_mu, E_exp, B_exp, true] # relativistic muons
	
	# Sampling the measured spectrum is a toy parent-mass model (includes background and detector smearing).
	# Also perform a fixed-mass control run; use jpsi_to_mumu(M, B_exp).
	M_mumu = sample_values(cdf_values, bin_positions, Nevents) #error("TODO: Simulate invariant mass of the J/psi using function from the Exersice 2")
	M_mumu = M_mumu .* 1.0u"GeV/c^2" ./ 1000.0
	M_mumu_sim = []
	pmu_minus = []
	pmu_plus = []
	pmu_minus_sim = []
	pmu_plus_sim = []

	for M in M_mumu
		# 1. Zerfall J/psi -> mu- + mu+ simulieren (p_minus kommt immer zuerst)
		p_minus, p_plus = jpsi_to_mumu(M, B_exp)

		# 2. Anfangszustände [t, x, y, z, E, px, py, pz] bauen
		r0_minus = [tmu0, xmu0, ymu0, zmu0, p_minus...]
		r0_plus  = [tmu0, xmu0, ymu0, zmu0, p_plus...]

		# 3. Trajektorien mit RK4 simulieren
		traj_minus = runge_kutta_4(eom, r0_minus, par_minus, tmumax, dtmu)
		traj_plus  = runge_kutta_4(eom, r0_plus,  par_plus,  tmumax, dtmu)

		# 4. Impulsbetrag aus zwei Bahnpunkten rekonstruieren
		R_minus, p_sim_minus = momentum_from_circle(traj_minus[1], traj_minus[2], -e, B_exp)
		R_plus,  p_sim_plus  = momentum_from_circle(traj_plus[1],  traj_plus[2],   e, B_exp)

		# 5. Rekonstruierte 4-Impulse und J/psi-Masse berechnen
		cos_th_m, phi_m = angles(p_minus[2], p_minus[3], p_minus[4])
		cos_th_p, phi_p = angles(p_plus[2],  p_plus[3],  p_plus[4])

		p4_minus_sim = four_momentum(m_mu, p_sim_minus, cos_th_m, phi_m)
		p4_plus_sim  = four_momentum(m_mu, p_sim_plus,  cos_th_p, phi_p)
		M_sim = uconvert(u"GeV/c^2", jpsi_from_mumu(p4_minus_sim, p4_plus_sim))

		# 6. Alle Arrays füllen
		push!(pmu_minus, norm(p_minus[2:4]))
		push!(pmu_plus,  norm(p_plus[2:4]))
		push!(pmu_minus_sim, p_sim_minus)
		push!(pmu_plus_sim,  p_sim_plus)
		push!(M_mumu_sim, M_sim)
	end

	begin
		# Differenzen berechnen und in keV/c bzw. keV/c^2 umrechnen
		dp_minus = ustrip.(u"keV/c", abs.(pmu_minus .- pmu_minus_sim))
		dp_plus  = ustrip.(u"keV/c", abs.(pmu_plus  .- pmu_plus_sim))
		rel_err  = ustrip.(abs.(pmu_minus .- pmu_minus_sim) ./ pmu_minus) .* 1e6
		dM       = ustrip.(u"keV/c^2", abs.(M_mumu .- M_mumu_sim))

		mean_val(x) = sum(x) / length(x)
		std_val(x)  = sqrt(sum((x .- mean_val(x)).^2) / (length(x) - 1))

		# Tabelle ausgeben
		println("No.\tΔp_μ- [keV/c]\tΔp_μ+ [keV/c]\tΔp/p [10^-6]\tΔM [keV/c²]")
		for i in 1:Nevents
			println(
				i, "\t",
				round(dp_minus[i], digits=3), "\t\t",
				round(dp_plus[i],  digits=3), "\t\t",
				round(rel_err[i],  digits=4), "\t\t",
				round(dM[i],       digits=2)
			)
		end

		println("-----------------------------------------------------------------")
		println(
			"Mean\t",
			round(mean_val(dp_minus), digits=3), " ± ", round(std_val(dp_minus), digits=3), "\t",
			round(mean_val(dp_plus),  digits=3), " ± ", round(std_val(dp_plus),  digits=3), "\t",
			round(mean_val(rel_err),  digits=4), "\t\t",
			round(mean_val(dM),       digits=2), " ± ", round(std_val(dM),       digits=2)
		)
	end
end

# ╔═╡ 230f7f9a-d2b8-4e56-ae57-5e1aafa41678
# ╠═╡ disabled = true
#=╠═╡

# Simulation of the J/psi decay to two muons and reconstraction of J/psi based on tracks of muons in the magnetic field
begin
	Nevents = 10
	tmu0, xmu0, ymu0, zmu0 = 0.0u"ns", 0.0u"m", 0.0u"m", 0.0u"m"
	tmumax, dtmu = 1.0u"ns", 0.01u"ns"
	E_exp = [0.0u"V/m", 0.0u"V/m", 0.0u"V/m"]
	B_exp = [0.0u"T", 1.0u"T", 0.0u"T"]
	par_minus = [-e, m_mu, E_exp, B_exp, true]
	par_plus = [e, m_mu, E_exp, B_exp, true] # relativistic muons
	
	# Sampling the measured spectrum is a toy parent-mass model (includes background and detector smearing).
	# Also perform a fixed-mass control run; use jpsi_to_mumu(M, B_exp).
	M_mumu = sample_values(cdf_values, bin_positions, Nevents) #error("TODO: Simulate invariant mass of the J/psi using function from the Exersice 2")
	M_mumu .= M_mumu .* 1.0u"GeV/c^2" ./ 1000.0
	M_mumu_sim = []
	pmu_minus = []
	pmu_plus = []
	pmu_minus_sim = []
	pmu_plus_sim = []
	
	#for M in M_mumu
		### Using functions provided in this exersice, implement simulation of the J/psi decay into two muons, simulate trajectory of the muons with Runge-Kutta method and reconstruct muons momenta. Fill all the arrays, initialized above. Compare reconstructed momenta with initial.
	#end

	for M in M_mumu
		# 1. Zerfall J/psi -> mu- + mu+ simulieren (p_minus kommt immer zuerst)
		p_minus, p_plus = jpsi_to_mumu(M, B_exp)

		# 2. Anfangszustände [t, x, y, z, E, px, py, pz] bauen
		r0_minus = [tmu0, xmu0, ymu0, zmu0, p_minus...]
		r0_plus  = [tmu0, xmu0, ymu0, zmu0, p_plus...]

		# 3. Trajektorien mit RK4 simulieren (Funktionsnamen f und rk4 ggf. an dein Notebook anpassen)
		traj_minus = runge_kutta_4(eom, r0_minus, par_minus, tmumax, dtmu)
		traj_plus  = runge_kutta_4(eom, r0_plus,  par_plus,  tmumax, dtmu)

		# 4. Impulsbetrag aus zwei Bahnpunkten rekonstruieren
		R_minus, p_sim_minus = momentum_from_circle(traj_minus[1], traj_minus[2], -e, B_exp)
		R_plus,  p_sim_plus  = momentum_from_circle(traj_plus[1],  traj_plus[2],   e, B_exp)

		# 5. Rekonstruierte 4-Impulse und J/psi-Masse berechnen
		cos_th_m, phi_m = angles(p_minus[2], p_minus[3], p_minus[4])
		cos_th_p, phi_p = angles(p_plus[2],  p_plus[3],  p_plus[4])

		p4_minus_sim = four_momentum(m_mu, p_sim_minus, cos_th_m, phi_m)
		p4_plus_sim  = four_momentum(m_mu, p_sim_plus,  cos_th_p, phi_p)
		M_sim = uconvert(u"GeV/c^2", jpsi_from_mumu(p4_minus_sim, p4_plus_sim))

		# 6. Alle Arrays füllen
		push!(pmu_minus, norm(p_minus[2:4]))
		push!(pmu_plus,  norm(p_plus[2:4]))
		push!(pmu_minus_sim, p_sim_minus)
		push!(pmu_plus_sim,  p_sim_plus)
		push!(M_mumu_sim, M_sim)
	end

begin
		# Differenzen berechnen und in keV/c bzw. keV/c^2 umrechnen
		dp_minus = ustrip.(u"keV/c", abs.(pmu_minus .- pmu_minus_sim))
		dp_plus  = ustrip.(u"keV/c", abs.(pmu_plus  .- pmu_plus_sim))
		rel_err  = ustrip.(abs.(pmu_minus .- pmu_minus_sim) ./ pmu_minus) .* 1e6
		dM       = ustrip.(u"keV/c^2", abs.(M_mumu .- M_mumu_sim))

		# Hilfsfunktionen für Mittelwert und Standardabweichung (ohne extra Paket)
		m(x) = sum(x) / length(x)
		s(x) = sqrt(sum((x .- m(x)).^2) / (length(x) - 1))

		# Tabelle ausgeben
		println("No.\tΔp_μ- [keV/c]\tΔp_μ+ [keV/c]\tΔp/p [10^-6]\tΔM [keV/c²]")
		for i in 1:Nevents
			println(
				i, "\t",
				round(dp_minus[i], digits=3), "\t\t",
				round(dp_plus[i],  digits=3), "\t\t",
				round(rel_err[i],  digits=4), "\t\t",
				round(dM[i],       digits=2)
			)
		end

		println("-----------------------------------------------------------------")
		println(
			"Mean\t",
			round(m(dp_minus), digits=3), " ± ", round(s(dp_minus), digits=3), "\t",
			round(m(dp_plus),  digits=3), " ± ", round(s(dp_plus),  digits=3), "\t",
			round(m(rel_err),  digits=4), "\t\t",
			round(m(dM),       digits=2), " ± ", round(s(dM),       digits=2)
		)
	end
	
end

  ╠═╡ =#

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
Distributions = "31c24e10-a181-5473-b8eb-7969acd0382f"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[compat]
Distributions = "0.25.112"
Plots = "1.40.8"
PlutoUI = "0.7.59"
Unitful = "1.21.0"
julia = "1.10"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.10.10"
manifest_format = "2.0"
project_hash = "899c0e57732d2b87cdfe3da12d75e4f4f67f6707"

[[deps.AbstractPlutoDingetjes]]
deps = ["Pkg"]
git-tree-sha1 = "6e1d2a35f2f90a4bc7c2ed98079b2ba09c35b83a"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.3.2"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.1"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"

[[deps.BitFlags]]
git-tree-sha1 = "0691e34b3bb8be9307330f88d1a3c3f25466c24d"
uuid = "d1d4a3ce-64b1-5f1a-9ba4-7e7e69966f35"
version = "0.1.9"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1b96ea4a01afe0ea4090c5c8039690672dd13f2e"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.9+0"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "LZO_jll", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "fde3bf89aead2e723284a8ff9cdf5b551ed700e8"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.5+0"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "962834c22b66e32aa10f7611c08c8ca4e20749a9"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.8"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "a656525c8b46aa6a1c76891552ed5381bb32ae7b"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.30.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "67e11ee83a43eb71ddc950302c53bf33f0690dfe"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.1"

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

    [deps.ColorTypes.weakdeps]
    StyledStrings = "f489334b-da3d-4c2e-b8f0-e476e12c162b"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "8b3b6f87ce8f65a2b4f857528fd8d70086cd72b1"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.11.0"
weakdeps = ["SpecialFunctions"]

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "Reexport"]
git-tree-sha1 = "37ea44092930b1811e666c3bc38065d7d87fcc74"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.1"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.1.1+0"

[[deps.ConcurrentUtilities]]
deps = ["Serialization", "Sockets"]
git-tree-sha1 = "d9d26935a0bcffc87d2613ce14c527c99fc543fd"
uuid = "f0e56b4a-5159-44fe-b623-3e5288b988bb"
version = "2.5.0"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "76b3b7c3925d943edf158ddb7f693ba54eb297a5"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"

[[deps.Dbus_jll]]
deps = ["Artifacts", "Expat_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "473e9afc9cf30814eb67ffa5f2db7df82c3ad9fd"
uuid = "ee1fde0b-3d02-5ea6-8484-8dfef6360eab"
version = "1.16.2+0"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
git-tree-sha1 = "9e2f36d3c96a820c678f2f1f1782582fcf685bae"
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"
version = "1.9.1"

[[deps.Distributions]]
deps = ["AliasTables", "FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "SpecialFunctions", "Statistics", "StatsAPI", "StatsBase", "StatsFuns"]
git-tree-sha1 = "3e6d038b77f22791b8e3472b7c633acea1ecac06"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.120"

    [deps.Distributions.extensions]
    DistributionsChainRulesCoreExt = "ChainRulesCore"
    DistributionsDensityInterfaceExt = "DensityInterface"
    DistributionsTestExt = "Test"

    [deps.Distributions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DensityInterface = "b429d917-457f-4dbc-8f4c-0cc954292b1d"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.6.0"

[[deps.EpollShim_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a4be429317c42cfae6a7fc03c31bad1970c310d"
uuid = "2702e6a9-849d-5ed8-8c21-79e8b8f9ee43"
version = "0.0.20230411+1"

[[deps.ExceptionUnwrapping]]
deps = ["Test"]
git-tree-sha1 = "d36f682e590a83d63d1c7dbd287573764682d12a"
uuid = "460bff9d-24e4-43bc-9d9f-a8973cb893f4"
version = "0.1.11"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "d55dffd9ae73ff72f1c0482454dcf2ec6c6c4a63"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.6.5+0"

[[deps.FFMPEG]]
deps = ["FFMPEG_jll"]
git-tree-sha1 = "83dc665d0312b41367b7263e8a4d172eac1897f4"
uuid = "c87230d0-a227-11e9-1b43-d7ebe4e7570a"
version = "0.4.4"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "3a948313e7a41eb1db7a1e733e6335f17b4ab3c4"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "7.1.1+0"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "6a70198746448456524cb442b8af316927ff3e1a"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.13.0"
weakdeps = ["PDMats", "SparseArrays", "Statistics"]

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStatisticsExt = "Statistics"

[[deps.FixedPointNumbers]]
deps = ["Statistics"]
git-tree-sha1 = "05882d6995ae5c12bb5f36dd2ed3f61c98cbb172"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.5"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "301b5d5d731a0654825f1f2e906990f7141a106b"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.16.0+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "2c5512e11c791d1baed2049c5652441b28fc6a31"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.13.4+0"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7a214fdac5ed5f59a22c2d9a885a16da1c74bbc7"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.17+0"

[[deps.GLFW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libglvnd_jll", "Xorg_libXcursor_jll", "Xorg_libXi_jll", "Xorg_libXinerama_jll", "Xorg_libXrandr_jll", "libdecor_jll", "xkbcommon_jll"]
git-tree-sha1 = "fcb0584ff34e25155876418979d4c8971243bb89"
uuid = "0656b61e-2033-5cc2-a64a-77c0f6c09b89"
version = "3.4.0+2"

[[deps.GR]]
deps = ["Artifacts", "Base64", "DelimitedFiles", "Downloads", "GR_jll", "HTTP", "JSON", "Libdl", "LinearAlgebra", "Preferences", "Printf", "Qt6Wayland_jll", "Random", "Serialization", "Sockets", "TOML", "Tar", "Test", "p7zip_jll"]
git-tree-sha1 = "1828eb7275491981fa5f1752a5e126e8f26f8741"
uuid = "28b8d3ca-fb5f-59d9-8090-bfdbd6d07a71"
version = "0.73.17"

[[deps.GR_jll]]
deps = ["Artifacts", "Bzip2_jll", "Cairo_jll", "FFMPEG_jll", "Fontconfig_jll", "FreeType2_jll", "GLFW_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libtiff_jll", "Pixman_jll", "Qt6Base_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "27299071cc29e409488ada41ec7643e0ab19091f"
uuid = "d2c73de3-f751-5644-a686-071e5b155ba9"
version = "0.73.17+0"

[[deps.GettextRuntime_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll"]
git-tree-sha1 = "45288942190db7c5f760f59c04495064eedf9340"
uuid = "b0724c58-0f36-5564-988d-3bb0596ebc4a"
version = "0.22.4+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "GettextRuntime_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "35fbd0cefb04a516104b8e183ce0df11b70a3f1a"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.84.3+0"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a6dbda1fd736d60cc477d99f2e7a042acfa46e8"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.15+0"

[[deps.Grisu]]
git-tree-sha1 = "53bb909d1151e57e2484c3d1b53e19552b887fb2"
uuid = "42e2da0e-8278-4e71-bc24-59509adca0fe"
version = "1.0.2"

[[deps.HTTP]]
deps = ["Base64", "CodecZlib", "ConcurrentUtilities", "Dates", "ExceptionUnwrapping", "Logging", "LoggingExtras", "MbedTLS", "NetworkOptions", "OpenSSL", "PrecompileTools", "Random", "SimpleBufferStream", "Sockets", "URIs", "UUIDs"]
git-tree-sha1 = "ed5e9c58612c4e081aecdb6e1a479e18462e041e"
uuid = "cd3eb016-35fb-5094-929b-558a96fad6f3"
version = "1.10.17"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "f923f9a774fcf3f5cb761bfa43aeadd689714813"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "8.5.1+0"

[[deps.HypergeometricFunctions]]
deps = ["LinearAlgebra", "OpenLibm_jll", "SpecialFunctions"]
git-tree-sha1 = "68c173f4f449de5b438ee67ed0c9c748dc31a2ec"
uuid = "34004b35-14d8-5ef3-9330-4cdb6864b03a"
version = "0.3.28"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "7134810b1afce04bbc1045ca1985fbe81ce17653"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "0.9.5"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "b6d6bfdd7ce25b0f9b2f6b3dd56b2673a66c8770"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "0.2.5"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"

[[deps.IrrationalConstants]]
git-tree-sha1 = "e2222959fbc6c19554dc15174c81bf7bf3aa691c"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.4"

[[deps.JLFzf]]
deps = ["REPL", "Random", "fzf_jll"]
git-tree-sha1 = "82f7acdc599b65e0f8ccd270ffa1467c21cb647b"
uuid = "1019f520-868f-41f5-a6de-eb00f4b6a39c"
version = "0.1.11"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "0533e564aae234aff59ab625543145446d8b6ec2"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.7.1"

[[deps.JSON]]
deps = ["Dates", "Mmap", "Parsers", "Unicode"]
git-tree-sha1 = "31e996f0a15c7b280ba9f76636b3ff9e2ae58c9a"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "0.21.4"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "eac1206917768cb54957c65a615460d87b455fc1"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.1.1+0"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "059aabebaa7c82ccb853dd4a0ee9d17796f7e1bc"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.3+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aaafe88dccbd957a8d82f7d05be9b69172e0cee3"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.0.1+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "eb62a3deb62fc6d8822c0c4bef73e4412419c5d8"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "18.1.8+0"

[[deps.LZO_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1c602b1127f4751facb671441ca72715cc95938a"
uuid = "dd4b983a-f0e5-5f8d-a1b7-129d4a5fb1ac"
version = "2.10.3+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "dda21b8cbd6a6c40d9d02a73230f9d70fed6918c"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.0"

[[deps.Latexify]]
deps = ["Format", "InteractiveUtils", "LaTeXStrings", "MacroTools", "Markdown", "OrderedCollections", "Requires"]
git-tree-sha1 = "4f34eaabe49ecb3fb0d58d6015e32fd31a733199"
uuid = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
version = "0.16.8"

    [deps.Latexify.extensions]
    DataFramesExt = "DataFrames"
    SparseArraysExt = "SparseArrays"
    SymEngineExt = "SymEngine"
    TectonicExt = "tectonic_jll"

    [deps.Latexify.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SymEngine = "123dc426-2d89-5057-bbad-38513e3affd8"
    tectonic_jll = "d7dd28d6-a5e6-559c-9131-7eb760cdacc5"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.4"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "MbedTLS_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.4.0+0"

[[deps.LibGit2]]
deps = ["Base64", "LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "MbedTLS_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.6.4+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "MbedTLS_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.0+1"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c8da7e6a91781c41a863611c7e966098d783c57a"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.4.7+0"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "be484f5c92fad0bd8acfef35fe017900b0b73809"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.0+0"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a31572773ac1b745e0343fe5e2c8ddda7a37e997"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.41.0+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "4ab7581296671007fc33f07a721631b8855f4b1d"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.1+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "321ccef73a96ba828cd51f2ab5b9f917fa73945a"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.41.0+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "13ca9e2586b89836fd20cccf56e57e2b9ae7f38f"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.3.29"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"

[[deps.LoggingExtras]]
deps = ["Dates", "Logging"]
git-tree-sha1 = "f02b56007b064fbfddb4c9cd60161b6dd0f40df3"
uuid = "e6f89c97-d47a-5376-807f-9c37f3926c36"
version = "1.1.0"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"

[[deps.MbedTLS]]
deps = ["Dates", "MbedTLS_jll", "MozillaCACerts_jll", "NetworkOptions", "Random", "Sockets"]
git-tree-sha1 = "c067a280ddc25f196b5e7df3877c6b226d390aaf"
uuid = "739be429-bea8-5141-9913-cc70e7f3736d"
version = "1.1.9"

[[deps.MbedTLS_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "c8ffd9c3-330d-5841-b78e-0817d7145fa1"
version = "2.28.2+1"

[[deps.Measures]]
git-tree-sha1 = "c13304c81eec1ed3af7fc20e75fb6b26092a1102"
uuid = "442fdcdd-2543-5da2-b0f3-8c86c306513e"
version = "0.3.2"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2023.1.10"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "9b8215b1ee9e78a293f99797cd31375471b2bcae"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.3"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.2.0"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6aa4566bb7ae78498a5e68943863fa8b5231b59"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.6+0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.23+4"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.5+0"

[[deps.OpenSSL]]
deps = ["BitFlags", "Dates", "MozillaCACerts_jll", "OpenSSL_jll", "Sockets"]
git-tree-sha1 = "f1a7e086c677df53e064e0fdd2c9d0b0833e3f6e"
uuid = "4d8831e6-92b7-49fb-bdf8-b643e874388c"
version = "1.5.0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "2ae7d4ddec2e13ad3bddf5c0796f7547cf682391"
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.2+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c392fc5dd032381919e3b22dd32d6443760ce7ea"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.5.2+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "05868e21324cede2207c6f0f466b4bfef6d5e7ee"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.1"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.42.0+1"

[[deps.PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "f07c06228a1c670ae4c87d1276b92c7c597fdda0"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.35"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "275a9a6d85dc86c24d03d1837a0010226a96f540"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.56.3+0"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools", "UUIDs"]
git-tree-sha1 = "7d2f8f21da5db6a806faf7b9b292296da42b2810"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "2.8.3"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "db76b1ecd5e9715f3d043cec13b2ec93ce015d53"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.44.2+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "REPL", "Random", "SHA", "Serialization", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.10.0"

[[deps.PlotThemes]]
deps = ["PlotUtils", "Statistics"]
git-tree-sha1 = "41031ef3a1be6f5bbbf3e8073f210556daeae5ca"
uuid = "ccf2f8ad-2431-5c83-bf29-c5338b663b6a"
version = "3.3.0"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Random", "Reexport", "StableRNGs", "Statistics"]
git-tree-sha1 = "3ca9a356cd2e113c420f2c13bea19f8d3fb1cb18"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.4.3"

[[deps.Plots]]
deps = ["Base64", "Contour", "Dates", "Downloads", "FFMPEG", "FixedPointNumbers", "GR", "JLFzf", "JSON", "LaTeXStrings", "Latexify", "LinearAlgebra", "Measures", "NaNMath", "Pkg", "PlotThemes", "PlotUtils", "PrecompileTools", "Printf", "REPL", "Random", "RecipesBase", "RecipesPipeline", "Reexport", "RelocatableFolders", "Requires", "Scratch", "Showoff", "SparseArrays", "Statistics", "StatsBase", "TOML", "UUIDs", "UnicodeFun", "UnitfulLatexify", "Unzip"]
git-tree-sha1 = "3db9167c618b290a05d4345ca70de6d95304a32a"
uuid = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
version = "1.40.17"

    [deps.Plots.extensions]
    FileIOExt = "FileIO"
    GeometryBasicsExt = "GeometryBasics"
    IJuliaExt = "IJulia"
    ImageInTerminalExt = "ImageInTerminal"
    UnitfulExt = "Unitful"

    [deps.Plots.weakdeps]
    FileIO = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
    GeometryBasics = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
    IJulia = "7073ff75-c697-5162-941a-fcdaad2a7d2a"
    ImageInTerminal = "d8c32880-2388-543b-8c61-d9f865259254"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "JSON", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "2d7662f95eafd3b6c346acdbfc11a762a2256375"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.69"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "5aa36f7049a63a1528fe8f7c3f2113413ffd4e1f"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.2.1"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "9306f6085165d270f7e3db02af26a400d580f5c6"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.4.3"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.PtrArrays]]
git-tree-sha1 = "1d36ef11a9aaf1e8b74dacc6a731dd1de8fd493d"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.3.0"

[[deps.Qt6Base_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Fontconfig_jll", "Glib_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "OpenSSL_jll", "Vulkan_Loader_jll", "Xorg_libSM_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Xorg_libxcb_jll", "Xorg_xcb_util_cursor_jll", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_keysyms_jll", "Xorg_xcb_util_renderutil_jll", "Xorg_xcb_util_wm_jll", "Zlib_jll", "libinput_jll", "xkbcommon_jll"]
git-tree-sha1 = "eb38d376097f47316fe089fc62cb7c6d85383a52"
uuid = "c0090381-4147-56d7-9ebc-da0b1113ec56"
version = "6.8.2+1"

[[deps.Qt6Declarative_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6ShaderTools_jll"]
git-tree-sha1 = "da7adf145cce0d44e892626e647f9dcbe9cb3e10"
uuid = "629bc702-f1f5-5709-abd5-49b8460ea067"
version = "6.8.2+1"

[[deps.Qt6ShaderTools_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll"]
git-tree-sha1 = "9eca9fc3fe515d619ce004c83c31ffd3f85c7ccf"
uuid = "ce943373-25bb-56aa-8eca-768745ed7b5a"
version = "6.8.2+1"

[[deps.Qt6Wayland_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6Declarative_jll"]
git-tree-sha1 = "e1d5e16d0f65762396f9ca4644a5f4ddab8d452b"
uuid = "e99dba38-086e-5de3-a5b1-6e4c66e897c3"
version = "6.8.2+1"

[[deps.QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "9da16da70037ba9d701192e27befedefb91ec284"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.11.2"

    [deps.QuadGK.extensions]
    QuadGKEnzymeExt = "Enzyme"

    [deps.QuadGK.weakdeps]
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"

[[deps.REPL]]
deps = ["InteractiveUtils", "Markdown", "Sockets", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"

[[deps.RecipesBase]]
deps = ["PrecompileTools"]
git-tree-sha1 = "5c3d09cc4f31f5fc6af001c250bf1278733100ff"
uuid = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
version = "1.3.4"

[[deps.RecipesPipeline]]
deps = ["Dates", "NaNMath", "PlotUtils", "PrecompileTools", "RecipesBase"]
git-tree-sha1 = "45cf9fd0ca5839d06ef333c8201714e888486342"
uuid = "01d81517-befc-4cb6-b9ec-a95719d0359c"
version = "0.6.12"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "852bd0f55565a9e973fcfee83a84413270224dc4"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.8.0"

[[deps.Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "58cdd8fb2201a6267e1db87ff148dd6c1dbd8ad8"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.5.1+0"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "9b81b8393e50b7d4e6d0a9f14e192294d3b7c109"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.3.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"

[[deps.Showoff]]
deps = ["Dates", "Grisu"]
git-tree-sha1 = "91eddf657aca81df9ae6ceb20b959ae5653ad1de"
uuid = "992d4aef-0814-514b-bc4d-f2e9a6c4116f"
version = "1.0.3"

[[deps.SimpleBufferStream]]
git-tree-sha1 = "f305871d2f381d21527c770d4788c06c097c9bc1"
uuid = "777ac1f9-54b0-4bf8-805c-2214025038e7"
version = "1.2.0"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "64d974c2e6fdf07f8155b5b2ca2ffa9069b608d9"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.2"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.10.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "41852b8679f78c8d8961eeadc8f62cef861a52e3"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.5.1"

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

    [deps.SpecialFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"

[[deps.StableRNGs]]
deps = ["Random"]
git-tree-sha1 = "95af145932c2ed859b63329952ce8d633719f091"
uuid = "860ef19b-820b-49d6-a774-d7a799459cd3"
version = "1.0.3"

[[deps.Statistics]]
deps = ["LinearAlgebra", "SparseArrays"]
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.10.0"

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "9d72a13a3f4dd3795a195ac5a44d7d6ff5f552ff"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.7.1"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "2c962245732371acd51700dbb268af311bddd719"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.6"

[[deps.StatsFuns]]
deps = ["HypergeometricFunctions", "IrrationalConstants", "LogExpFunctions", "Reexport", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "8e45cecc66f3b42633b8ce14d431e8e57a3e242e"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "1.5.0"

    [deps.StatsFuns.extensions]
    StatsFunsChainRulesCoreExt = "ChainRulesCore"
    StatsFunsInverseFunctionsExt = "InverseFunctions"

    [deps.StatsFuns.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.2.1+1"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.Tricks]]
git-tree-sha1 = "372b90fe551c019541fafc6ff034199dc19c8436"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.12"

[[deps.URIs]]
git-tree-sha1 = "bef26fb046d031353ef97a82e3fdb6afe7f21b1a"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.6.1"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unitful]]
deps = ["Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "6258d453843c466d84c17a58732dda5deeb8d3af"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.24.0"

    [deps.Unitful.extensions]
    ConstructionBaseUnitfulExt = "ConstructionBase"
    ForwardDiffExt = "ForwardDiff"
    InverseFunctionsUnitfulExt = "InverseFunctions"
    PrintfExt = "Printf"

    [deps.Unitful.weakdeps]
    ConstructionBase = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"
    Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.UnitfulLatexify]]
deps = ["LaTeXStrings", "Latexify", "Unitful"]
git-tree-sha1 = "af305cc62419f9bd61b6644d19170a4d258c7967"
uuid = "45397f5d-5981-4c77-b2b3-fc36d6e9b728"
version = "1.7.0"

[[deps.Unzip]]
git-tree-sha1 = "ca0969166a028236229f63514992fc073799bb78"
uuid = "41fe7b60-77ed-43a1-b4f0-825fd5a5650d"
version = "0.2.0"

[[deps.Vulkan_Loader_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Wayland_jll", "Xorg_libX11_jll", "Xorg_libXrandr_jll", "xkbcommon_jll"]
git-tree-sha1 = "2f0486047a07670caad3a81a075d2e518acc5c59"
uuid = "a44049a8-05dd-5a78-86c9-5fde0876e88c"
version = "1.3.243+0"

[[deps.Wayland_jll]]
deps = ["Artifacts", "EpollShim_jll", "Expat_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "96478df35bbc2f3e1e791bc7a3d0eeee559e60e9"
uuid = "a2964d1f-97da-50d4-b82a-358c7fce9d89"
version = "1.24.0+0"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "fee71455b0aaa3440dfdd54a9a36ccef829be7d4"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.1+0"

[[deps.Xorg_libICE_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a3ea76ee3f4facd7a64684f9af25310825ee3668"
uuid = "f67eecfb-183a-506d-b269-f58e52b52d7c"
version = "1.1.2+0"

[[deps.Xorg_libSM_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libICE_jll"]
git-tree-sha1 = "9c7ad99c629a44f81e7799eb05ec2746abb5d588"
uuid = "c834827a-8449-5923-a945-d239c165b7dd"
version = "1.2.6+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "b5899b25d17bf1889d25906fb9deed5da0c15b3b"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.12+0"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXcursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXfixes_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "6c74ca84bbabc18c4547014765d194ff0b4dc9da"
uuid = "935fb764-8cf2-53bf-bb30-45bb1f8bf724"
version = "1.2.4+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "a4c0ee07ad36bf8bbce1c3bb52d21fb1e0b987fb"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.7+0"

[[deps.Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "9caba99d38404b285db8801d5c45ef4f4f425a6d"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "6.0.1+0"

[[deps.Xorg_libXi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXfixes_jll"]
git-tree-sha1 = "a376af5c7ae60d29825164db40787f15c80c7c54"
uuid = "a51aa0fd-4e3c-5386-b890-e753decda492"
version = "1.8.3+0"

[[deps.Xorg_libXinerama_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll"]
git-tree-sha1 = "a5bc75478d323358a90dc36766f3c99ba7feb024"
uuid = "d1454406-59df-5ea1-beac-c340f2130bc3"
version = "1.1.6+0"

[[deps.Xorg_libXrandr_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "aff463c82a773cb86061bce8d53a0d976854923e"
uuid = "ec84b674-ba8e-5d96-8ba1-2a689ba10484"
version = "1.5.5+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "7ed9347888fac59a618302ee38216dd0379c480d"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.12+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_libxkbfile_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "e3150c7400c41e207012b41659591f083f3ef795"
uuid = "cc61e674-0454-545c-8b26-ed2c68acab7a"
version = "1.1.3+0"

[[deps.Xorg_xcb_util_cursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_jll", "Xorg_xcb_util_renderutil_jll"]
git-tree-sha1 = "c5bf2dad6a03dfef57ea0a170a1fe493601603f2"
uuid = "e920d4aa-a673-5f3a-b3d7-f755a4d47c43"
version = "0.1.5+0"

[[deps.Xorg_xcb_util_image_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "f4fc02e384b74418679983a97385644b67e1263b"
uuid = "12413925-8142-5f55-bb0e-6d7ca50bb09b"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll"]
git-tree-sha1 = "68da27247e7d8d8dafd1fcf0c3654ad6506f5f97"
uuid = "2def613f-5ad1-5310-b15b-b15d46f528f5"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_keysyms_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "44ec54b0e2acd408b0fb361e1e9244c60c9c3dd4"
uuid = "975044d2-76e6-5fbe-bf08-97ce7c6574c7"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_renderutil_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "5b0263b6d080716a02544c55fdff2c8d7f9a16a0"
uuid = "0d47668e-0667-5a69-a72c-f761630bfb7e"
version = "0.3.10+0"

[[deps.Xorg_xcb_util_wm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "f233c83cad1fa0e70b7771e0e21b061a116f2763"
uuid = "c22f9ab0-d5fe-5066-847c-f4bb1cd4e361"
version = "0.4.2+0"

[[deps.Xorg_xkbcomp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxkbfile_jll"]
git-tree-sha1 = "801a858fc9fb90c11ffddee1801bb06a738bda9b"
uuid = "35661453-b289-5fab-8a00-3d9160c6a3a4"
version = "1.4.7+0"

[[deps.Xorg_xkeyboard_config_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xkbcomp_jll"]
git-tree-sha1 = "00af7ebdc563c9217ecc67776d1bbf037dbcebf4"
uuid = "33bec58e-1273-512f-9401-5d533626f822"
version = "2.44.0+0"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.2.13+1"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "446b23e73536f84e8037f5dce465e92275f6a308"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.eudev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c3b0e6196d50eab0c5ed34021aaa0bb463489510"
uuid = "35ca27e7-8b34-5b7f-bca9-bdc33f59eb06"
version = "3.2.14+0"

[[deps.fzf_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6a34e0e0960190ac2a4363a1bd003504772d631"
uuid = "214eeab7-80f7-51ab-84ad-2988db7cef09"
version = "0.61.1+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "4bba74fa59ab0755167ad24f98800fe5d727175b"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.12.1+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "125eedcb0a4a0bba65b657251ce1d27c8714e9d6"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.17.4+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.11.0+0"

[[deps.libdecor_jll]]
deps = ["Artifacts", "Dbus_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "Pango_jll", "Wayland_jll", "xkbcommon_jll"]
git-tree-sha1 = "9bf7903af251d2050b467f76bdbe57ce541f7f4f"
uuid = "1183f4f0-6f2a-5f1a-908b-139f9cdfea6f"
version = "0.2.2+0"

[[deps.libevdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "56d643b57b188d30cccc25e331d416d3d358e557"
uuid = "2db6ffa8-e38f-5e21-84af-90c45d0032cc"
version = "1.13.4+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "646634dd19587a56ee2f1199563ec056c5f228df"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.4+0"

[[deps.libinput_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "eudev_jll", "libevdev_jll", "mtdev_jll"]
git-tree-sha1 = "91d05d7f4a9f67205bd6cf395e488009fe85b499"
uuid = "36db933b-70db-51c0-b978-0f229ee0e533"
version = "1.28.1+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "07b6a107d926093898e82b3b1db657ebe33134ec"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.50+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll"]
git-tree-sha1 = "11e1772e7f3cc987e9d3de991dd4f6b2602663a5"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.8+0"

[[deps.mtdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b4d631fd51f2e9cdd93724ae25b2efc198b059b1"
uuid = "009596ad-96f7-51b1-9f1b-5ce2d5e8a71e"
version = "1.1.7+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.52.0+1"

[[deps.p7zip_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.4.0+2"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "14cc7083fc6dff3cc44f2bc435ee96d06ed79aa7"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "10164.0.1+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e7b67590c14d487e734dcb925924c5dc43ec85f3"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "4.1.0+0"

[[deps.xkbcommon_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xkeyboard_config_jll"]
git-tree-sha1 = "fbf139bce07a534df0e699dbb5f5cc9346f95cc1"
uuid = "d8fb68d0-12a3-5cfd-a85a-d49703b185fd"
version = "1.9.2+0"
"""

# ╔═╡ Cell order:
# ╠═ac552774-8faa-11ef-257f-ad04db824377
# ╠═2c98922d-4d5f-421f-bd6b-58b420e7536b
# ╠═2ebbb9e5-c7ec-41fb-8178-b306f97a1698
# ╟─efdd6d2d-2f5b-49a6-910b-098899bc59e3
# ╟─33699dc6-4d43-480f-905e-2674db611b22
# ╠═cc9d7ea9-91ce-472c-abfe-a67d8d55403e
# ╠═0aee2d4a-42fb-4569-b199-d7535d811baa
# ╠═884fc9f1-139a-49c4-bb0e-735715db0e84
# ╠═4173869b-55f8-458f-8789-af44d022ebfd
# ╠═acf9c865-02a4-488c-b0b2-11c9adbe4f83
# ╠═096a3b73-bdce-4a38-9ce0-bb186601c2e4
# ╠═01ffa2e0-d25d-4694-aed7-537b4535e1ab
# ╠═224af2f9-e334-4289-8890-46393cc193bc
# ╠═96002c68-50b6-409b-ad31-c2a7967414b0
# ╠═fdb4435f-39e5-4608-bc8d-69bbc6399f1c
# ╠═55ba1fd6-b604-4ce4-bcf7-b1c17581c019
# ╠═5dcc4304-2ded-4adb-a1dc-ff5163735f56
# ╠═3b5cbccf-5069-4a25-8738-250510acf9e2
# ╠═86e3f1f4-8e36-442d-86e3-5d8cec6ef0c5
# ╠═c842b0b9-e334-4c2f-99f4-e5f9267bb200
# ╠═42f9c697-6460-4b90-a372-913876997229
# ╠═042212eb-684d-446b-9785-3c127ad9f732
# ╠═39481270-26dc-4eb3-9fd1-d83ac1f4bf03
# ╠═ddefd433-a462-4fd9-807f-8e3a45cf07f5
# ╠═01e2eca6-ae5c-4bf1-a22a-cea64b869d9b
# ╠═5d352f88-8d33-4d0d-ad57-9bbb99773831
# ╠═7df5fae0-614e-4c36-a073-680e7aaec332
# ╠═459b7567-d5fc-464d-9561-3c5141469df9
# ╠═3567a205-65fb-4a28-a4f1-4334587e510d
# ╠═93a82374-9227-401e-b875-c453e08ddafa
# ╠═d339e66c-6c43-46fd-af99-dc7a8eb6520d
# ╠═656ad6f0-245d-4b19-900c-1cde79359476
# ╠═b85856c4-b722-4f0c-a3f3-7566938173da
# ╠═1b9921eb-746b-4fdf-b5e2-f83c87c989e5
# ╠═b0b544b1-e26c-49d8-87cf-1002142534c7
# ╠═7c274fb6-ccfe-484e-9c5b-321225186cb6
# ╠═d2c1d638-f2c1-4834-9235-a9d55dbaa866
# ╠═6bb3a02f-4882-4626-9417-f3aa07521eb6
# ╠═9431493e-8a10-4af6-904b-c1a03625932c
# ╠═33074b6a-c172-4544-a575-0649e7664632
# ╟─a86ea674-31a0-4285-9d33-84ffbdedeabd
# ╠═2e8ccf97-d9f8-4683-8ad6-c9e2cdbbf80c
# ╠═a69583de-164d-40c3-9562-134cdd19f6c5
# ╠═2467d8b6-0619-490f-baa2-da6a0fc8e99e
# ╠═fff49acf-28ba-4ca4-8f47-e07dd32f446e
# ╠═66832ec3-d47c-4ac6-b5ad-f8625a03d5b5
# ╠═57ce7bb6-ad24-44e3-8a02-460078a3325e
# ╠═dc286863-bf42-40e0-974b-e3f229dcf2d5
# ╠═3ba42e77-8b8e-49d7-9def-ad35a56bea19
# ╠═5dd51551-9e65-417f-b180-8d48a6f83f56
# ╠═230f7f9a-d2b8-4e56-ae57-5e1aafa41678
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
