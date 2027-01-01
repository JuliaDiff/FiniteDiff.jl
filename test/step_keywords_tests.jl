using FiniteDiff, Test

@testset "Step keywords" begin
    x = [2.0]
    steps = Float64[]
    f(t) = (push!(steps, t); t^2)
    g(t) = (push!(steps, t[1]); t[1]^2)
    function g!(out, t)
        push!(steps, t[1])
        out[1] = t[1]^2
        out
    end

    kwargs = (; relstep = 0.01, absstep = 0.1, dir = -1)
    forward = Val(:forward)

    @test FiniteDiff.finite_difference_derivative(f, x, forward; kwargs...) ≈ [3.9]
    @test minimum(steps) ≈ 1.9
    empty!(steps)
    df = similar(x)
    FiniteDiff.finite_difference_derivative!(df, f, x, forward; kwargs...)
    @test df ≈ [3.9]
    @test minimum(steps) ≈ 1.9
    empty!(steps)
    FiniteDiff.finite_difference_gradient!(df, g, x, forward; kwargs...)
    @test df ≈ [3.9]
    @test minimum(steps) ≈ 1.9
    empty!(steps)
    FiniteDiff.finite_difference_jvp!(df, g!, x, [1.0], forward; kwargs...)
    @test df ≈ [3.9]
    @test minimum(steps) ≈ 1.9

    empty!(steps)
    jac = zeros(1, 1)
    FiniteDiff.finite_difference_jacobian!(jac, g!, x, forward; kwargs...)
    @test jac[1, 1] ≈ 3.9
    @test minimum(steps) ≈ 1.9

    empty!(steps)
    xview = view([2.0, 3.0], [1])
    FiniteDiff.finite_difference_gradient!(df, g, xview, forward; kwargs...)
    @test df ≈ [3.9]
    @test minimum(steps) ≈ 1.9

    empty!(steps)
    FiniteDiff.finite_difference_gradient!(df, g, x, forward;
        relstep = 0.1, absstep = 0.01, dir = -1)
    @test df ≈ [3.8]
    @test minimum(steps) ≈ 1.8
end
