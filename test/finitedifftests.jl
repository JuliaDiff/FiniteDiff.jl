using FiniteDiff, Test, LinearAlgebra, Accessors, SparseArrays, StaticArrays, ArrayInterface

# code quality guards
@test isempty(detect_unbound_args(FiniteDiff))
@test isempty(detect_ambiguities(FiniteDiff))

# TODO: add tests for GPUArrays
# TODO: add tests for DEDataArrays

# Derivative tests
x = collect(range(-2π, stop=2π, length=100))
y = sin.(x)
df = fill(0.0, 100)
epsilon = fill(0.0, 100)
df_ref = cos.(x)
forward_cache = FiniteDiff.DerivativeCache(x, y, epsilon, Val{:forward})
central_cache = FiniteDiff.DerivativeCache(x, nothing, epsilon, Val{:central})
complex_cache = FiniteDiff.DerivativeCache(x, nothing, nothing, Val{:complex})

err_func(a, b) = maximum(abs.(a - b))

@time @testset "Derivative single point f : R -> R tests" begin
    @test err_func(FiniteDiff.finite_difference_derivative(sin, π / 4, Val{:forward}), √2 / 2) < 1e-4
    @test err_func(FiniteDiff.finite_difference_derivative(x -> x > π / 4 ? error() : sin(x), π / 4, Val{:forward}, dir=-1), √2 / 2) < 1e-4
    @test_throws Any err_func(FiniteDiff.finite_difference_derivative(x -> x >= π / 4 ? error() : sin(x), π / 4, Val{:forward}), √2 / 2) < 1e-4
    @test err_func(FiniteDiff.finite_difference_derivative(sin, π / 4, Val{:central}), √2 / 2) < 1e-8
    @test err_func(FiniteDiff.finite_difference_derivative(sin, π / 4, Val{:complex}), √2 / 2) < 1e-15
end

@time @testset "Derivative StridedArray f : R -> R tests" begin
    @test err_func(FiniteDiff.finite_difference_derivative(sin, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_derivative(sin, x, Val{:central}), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_derivative(sin, x, Val{:complex}), df_ref) < 1e-15

    @test err_func(FiniteDiff.finite_difference_derivative(sin, x, Val{:forward}, eltype(x), y, epsilon), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_derivative(sin, x, Val{:central}, eltype(x), y, epsilon), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_derivative(sin, x, Val{:complex}, eltype(x), y, epsilon), df_ref) < 1e-15

    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, Val{:central}), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, Val{:complex}), df_ref) < 1e-15

    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, Val{:forward}, eltype(x), y, epsilon), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, Val{:central}, eltype(x), y, epsilon), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, Val{:complex}, eltype(x), y, epsilon), df_ref) < 1e-15

    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, forward_cache), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, central_cache), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_derivative!(df, sin, x, complex_cache), df_ref) < 1e-15
end

x = x + im * x
f(x) = sin(x) + cos(x)
y = f.(x)
df = zero(x)
epsilon = similar(real(x))
df_ref = cos.(x) - sin.(x)
forward_cache = FiniteDiff.DerivativeCache(x, y, epsilon, Val{:forward})
central_cache = FiniteDiff.DerivativeCache(x, y, epsilon, Val{:central})

@time @testset "Derivative single point f : C -> C tests" begin
    @test err_func(FiniteDiff.finite_difference_derivative(f, π / 4 + im * π / 4, Val{:forward}, Val{:Complex}), cos(π / 4 + im * π / 4) - sin(π / 4 + im * π / 4)) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, π / 4 + im * π / 4, Val{:central}, Val{:Complex}), cos(π / 4 + im * π / 4) - sin(π / 4 + im * π / 4)) < 1e-7
end

@time @testset "Derivative StridedArray f : C -> C tests" begin
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, eltype(x), y), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}, eltype(x), y), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, eltype(x), y, epsilon), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}, eltype(x), y, epsilon), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, eltype(x)), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, eltype(x)), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, eltype(x), y), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, eltype(x), y), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, eltype(x), y, epsilon), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, eltype(x), y, epsilon), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, forward_cache), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, central_cache), df_ref) < 1e-6
end

x = collect(range(-2π, stop=2π, length=100))
f(x) = sin(x) + im * cos(x)
y = f.(x)
df = fill(zero(Complex{eltype(x)}), size(x))
epsilon = similar(real(x))
df_ref = cos.(x) - im * sin.(x)
forward_cache = FiniteDiff.DerivativeCache(x, y, epsilon, Val{:forward}, eltype(df))
central_cache = FiniteDiff.DerivativeCache(x, y, epsilon, Val{:central}, eltype(df))

@time @testset "Derivative single point f : R -> C tests" begin
    @test err_func(FiniteDiff.finite_difference_derivative(f, π / 4, Val{:forward}, Val{:Complex}), cos(π / 4) - im * sin(π / 4)) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, π / 4, Val{:central}, Val{:Complex}), cos(π / 4) - im * sin(π / 4)) < 1e-7
end

@time @testset "Derivative StridedArray f : R -> C tests" begin
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, Complex{eltype(x)}), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, Complex{eltype(x)}, relstep=sqrt(eps())), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}, Complex{eltype(x)}), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, Complex{eltype(x)}, y), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, Complex{eltype(x)}, y, relstep=sqrt(eps())), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}, Complex{eltype(x)}, y), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, Complex{eltype(x)}, y, epsilon), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, Complex{eltype(x)}, y, epsilon, relstep=sqrt(eps())), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}, Complex{eltype(x)}, y, epsilon), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, Complex{eltype(x)}), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, Complex{eltype(x)}, relstep=sqrt(eps())), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, Complex{eltype(x)}), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, Complex{eltype(x)}, y), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, Complex{eltype(x)}, y, relstep=sqrt(eps())), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, Complex{eltype(x)}, y), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, Complex{eltype(x)}, y, epsilon), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, Complex{eltype(x)}, y, epsilon, relstep=sqrt(eps())), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, Complex{eltype(x)}, y, epsilon), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, forward_cache), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, forward_cache, relstep=sqrt(eps())), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, central_cache), df_ref) < 1e-6
end

#=
x = x + im*x
f(x) = abs2(x)
y = f.(x)
df = fill(zero(eltype(x)), size(x))
epsilon = similar(real(x))
df_ref = 2*conj.(x)
forward_cache = FiniteDiff.DerivativeCache(x, y, epsilon, Val{:forward}, eltype(df))
central_cache = FiniteDiff.DerivativeCache(x, y, epsilon, Val{:central}, eltype(df))
@show typeof(FiniteDiff.finite_difference_derivative(f, 1.+im*1., Val{:forward}, real(eltype(x))))

@time @testset "Derivative single point f : C -> R tests" begin
    @test err_func(FiniteDiff.finite_difference_derivative(f, 1.+im*1., Val{:forward}, real(eltype(x))), 2.-2.*im) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, 1.+im*1., Val{:central}, real(eltype(x))), 2.-2.*im) < 1e-7
end

@time @testset "Derivative StridedArray f : C -> R tests" begin
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, real(eltype(x))), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}, real(eltype(x))), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, real(eltype(x)), y), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}, real(eltype(x)), y), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:forward}, real(eltype(x)), y, epsilon), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative(f, x, Val{:central}, real(eltype(x)), y, epsilon), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, real(eltype(x))), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, real(eltype(x))), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, real(eltype(x)), y), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, real(eltype(x)), y), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:forward}, real(eltype(x)), y, epsilon), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, Val{:central}, real(eltype(x)), y, epsilon), df_ref) < 1e-6

    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, forward_cache), df_ref) < 1e-3
    @test err_func(FiniteDiff.finite_difference_derivative!(df, f, x, central_cache), df_ref) < 1e-6
end
=#

# Gradient tests

@testset "Generic forward gradients evaluate the baseline once" begin
    for T in (Float32, Float64, ComplexF64)
        x = reshape(T[1, -2, 3, -4], 2, 2)
        T <: Complex && (x .+= im)
        calls = Ref(0)
        f = y -> (calls[] += 1; sum(abs2, y))
        perturbations = length(x) * (T <: Complex ? 2 : 1)
        df = similar(x)
        cache = FiniteDiff.GradientCache(df, x, Val(:forward))
        for point in (x, 2x)
            calls[] = 0
            FiniteDiff.finite_difference_gradient!(df, f, point, cache)
            @test calls[] == perturbations + 1
            @test df ≈ 2point rtol=5sqrt(eps(real(T)))
        end
        with_fx = FiniteDiff.GradientCache(sum(abs2, x), copy(x), copy(x), copy(x),
            Val(:forward), T)
        calls[] = 0
        FiniteDiff.finite_difference_gradient!(df, f, x, with_fx)
        @test calls[] == perturbations
        @test df ≈ 2x rtol=5sqrt(eps(real(T)))
    end
    empty_x = zeros(0, 2)
    @test FiniteDiff.finite_difference_gradient(_ -> error("empty input"),
        empty_x, Val(:forward)) == empty_x
end

f(x) = 2x[1] + x[2]^2
x = rand(2)
z = copy(x)
ff(k) = !all(k .<= z) ? error() : f(k)
fx = f(x)
df = fill(0.0, 2)
df_ref = [2.0, 2 * x[2]]
forward_cache = FiniteDiff.GradientCache(df, x, Val{:forward})
central_cache = FiniteDiff.GradientCache(df, x, Val{:central})
complex_cache = FiniteDiff.GradientCache(df, x, Val{:complex})

@time @testset "Gradient of f:vector->scalar real-valued tests" begin
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(ff, x, Val{:forward}, dir=-1), df_ref) < 1e-4
    @test_throws Any err_func(FiniteDiff.finite_difference_gradient(ff, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}, relstep=sqrt(eps())), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:central}), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:complex}), df_ref) < 1e-15

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:forward}, relstep=sqrt(eps())), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:central}), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:complex}), df_ref) < 1e-15

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, forward_cache), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, forward_cache, relstep=sqrt(eps())), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, central_cache), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, complex_cache), df_ref) < 1e-15
end

f(x) = 2x[1] + im * 2x[1] + x[2]^2
x = x + im * x
fx = f(x)
df = zero(x)
df_ref = conj([2.0 + 2.0 * im, 2.0 * x[2]])
forward_cache = FiniteDiff.GradientCache(df, x, Val{:forward})
central_cache = FiniteDiff.GradientCache(df, x, Val{:central})

@time @testset "Gradient of f : C^N -> C tests" begin
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}, relstep=sqrt(eps())), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:central}), df_ref) < 1e-8

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:forward}, relstep=sqrt(eps())), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:central}), df_ref) < 1e-8

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, forward_cache), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, forward_cache, relstep=sqrt(eps())), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, central_cache), df_ref) < 1e-8
end

f(x) = sum(abs2, x)
x = ones(2) * (1 + im)
fx = f(x)
df = zero(x)
df_ref = 2 * x
forward_cache = FiniteDiff.GradientCache(df, x, Val{:forward})
central_cache = FiniteDiff.GradientCache(df, x, Val{:central})

@time @testset "Gradient of f : C^N -> R tests" begin
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:central}), df_ref) < 1e-8

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:central}), df_ref) < 1e-8

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, forward_cache), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, central_cache), df_ref) < 1e-8
end

f(x) = 2 * x[1] + im * x[2]^2
x = ones(2)
fx = f(x)
df = fill(zero(eltype(fx)), size(x))
df_ref = [2.0, -im * 2 * x[2]]
forward_cache = FiniteDiff.GradientCache(df, x, Val{:forward}, eltype(df))
central_cache = FiniteDiff.GradientCache(df, x, Val{:central}, eltype(df))

@time @testset "Gradient of f : R^N -> C tests" begin
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}, eltype(df)), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:central}, eltype(df)), df_ref) < 1e-8

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:forward}, eltype(df)), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:central}, eltype(df)), df_ref) < 1e-8

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, forward_cache), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, central_cache), df_ref) < 1e-8
end

f(df, x) = (df[1] = sin(x); df[2] = cos(x); df)
z = x = 2π * rand()
fx = fill(0.0, 2)
f(fx, x)
ff(df, x) = !all(x .<= z) ? error() : f(df, x)
df = fill(0.0, 2)
df_ref = [cos(x), -sin(x)]
forward_cache = FiniteDiff.GradientCache(df, x, Val{:forward})
central_cache = FiniteDiff.GradientCache(df, x, Val{:central})
complex_cache = FiniteDiff.GradientCache(df, x, Val{:complex})


@time @testset "Gradient of f:scalar->vector real-valued tests" begin
    @test_broken err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}, eltype(x), Val{true}, fx), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(ff, x, Val{:forward}, eltype(x), Val{true}, fx, dir=-1), df_ref) < 1e-4
    @test_throws Any err_func(FiniteDiff.finite_difference_gradient(ff, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:central}, eltype(x), Val{true}, fx), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:complex}, eltype(x), Val{true}, fx), df_ref) < 1e-15

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:central}), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:complex}), df_ref) < 1e-15

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, forward_cache), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, central_cache), df_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, complex_cache), df_ref) < 1e-15
end

@time @testset "Gradient of f:scalar->vector with immutable output" begin
    # Regression test: finite_difference_gradient with scalar x must work
    # when f returns immutable arrays, since the out-of-place API should
    # never need to mutate the result. This failed previously because the
    # cached version called finite_difference_gradient! which used @. df = ...
    # to write into an immutable buffer.
    #
    # We use a wrapper around a regular Vector that blocks setindex! to
    # simulate immutable array types (like StaticArrays.SVector or
    # ArrayPartition containing SVectors).
    struct ReadOnlyVec{T} <: AbstractVector{T}
        data::Vector{T}
    end
    Base.size(v::ReadOnlyVec) = size(v.data)
    Base.getindex(v::ReadOnlyVec, i::Int) = v.data[i]
    Base.setindex!(::ReadOnlyVec, _, ::Int) = error("ReadOnlyVec does not support setindex!")
    Base.similar(v::ReadOnlyVec) = ReadOnlyVec(zeros(eltype(v), length(v)))
    Base.zero(v::ReadOnlyVec) = ReadOnlyVec(zeros(eltype(v), length(v)))
    # Out-of-place broadcast returns a plain Vector (like SVector .+ SVector returns SVector)
    Base.BroadcastStyle(::Type{<:ReadOnlyVec}) = Broadcast.DefaultArrayStyle{1}()

    g(t) = ReadOnlyVec([sin(t), cos(t)])
    t0 = 1.0
    g_ref = [cos(t0), -sin(t0)]

    # Out-of-place cached version (the bug path)
    df_template = similar(g(t0))
    for fdtype in (Val(:forward), Val(:central))
        cache = FiniteDiff.GradientCache(df_template, t0, fdtype, Float64, Val(false))
        result = FiniteDiff.finite_difference_gradient(g, t0, cache)
        @test err_func(collect(result), g_ref) < 1e-4
    end
end

f(df, x) = (df[1] = sin(x); df[2] = cos(x); df)
x = (2π * rand()) * (1 + im)
fx = fill(zero(typeof(x)), 2)
f(fx, x)
df = zero(fx)
df_ref = [cos(x), -sin(x)]
forward_cache = FiniteDiff.GradientCache(df, x, Val{:forward})
central_cache = FiniteDiff.GradientCache(df, x, Val{:central})

@time @testset "Gradient of f:vector->scalar complex-valued tests" begin
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:forward}, eltype(x), Val{true}, fx), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient(f, x, Val{:central}, eltype(x), Val{true}, fx), df_ref) < 3e-7

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:forward}), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, Val{:central}), df_ref) < 3e-7

    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, forward_cache), df_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_gradient!(df, f, x, central_cache), df_ref) < 3e-7
end

# Force specialization on the function argument. Without `::F where {F}`, Julia
# does not specialize this helper on `_f` (a bare Function it only forwards), so
# the inner call dispatches dynamically and the wrapper itself allocates ~48
# bytes on 1.10/1.11 (0 on 1.12+) — a measurement artifact, not library work.
function ret_allocs(res, _f::F, x, cache) where {F}
    allocs = @allocated FiniteDiff.finite_difference_gradient!(res, _f, x, cache)
    allocs
end

@time @testset "Non-allocating cache construction" begin
    _f(x) = x[1]^2 + x[2]^2
    _∇f(x) = [2x[1], 2x[2]]
    x = [1.7, 2.0]
    gradcache_def = FiniteDiff.GradientCache(_f(x), copy(x), copy(x), copy(x))
    gradcache_fd = FiniteDiff.GradientCache(_f(x),copy(x), copy(x), copy(x), Val(:forward))
    gradcache_fdrt = FiniteDiff.GradientCache(_f(x),copy(x), copy(x), copy(x), Val(:forward), Float64)
    gradcache_fdrtiip = FiniteDiff.GradientCache(_f(x),copy(x), copy(x), copy(x), Val(:forward), Float64, Val(false))
    gradcache_rtiip = FiniteDiff.GradientCache(_f(x),copy(x), copy(x), copy(x), Val(:central), Float64, Val(false))
    gradcache_iip = FiniteDiff.GradientCache(_f(x),copy(x), copy(x), copy(x), Val(:central), Float64, Val(false))

    # Gradient computation
    res = zero(x)
    FiniteDiff.finite_difference_gradient!(res, _f, x, gradcache_def)
    @test res ≈ _∇f(x)
    for cache in [gradcache_def, gradcache_fd, gradcache_fdrt, gradcache_fdrtiip, gradcache_rtiip, gradcache_iip]
        res = zero(x)
        FiniteDiff.finite_difference_gradient!(res, _f, x, cache)
        @test res ≈ _∇f(x)
        @test ret_allocs(res, _f, x, cache) == 0

        # Can we now change the field?
        _x = rand(2)
        _cache = deepcopy(cache)
        _cache = @set _cache.fx = _f(_x)
        FiniteDiff.finite_difference_gradient!(res, _f,_x, _cache)
        @test res ≈ _∇f(_x)
        @test ret_allocs(res, _f, _x, _cache) == 0
    end

    _g(x) = x[1]^2 + x[2]
    _∇g(x) = [2x[1], 1.0]
    x = [1.0, 3.0]
    fx = _g(x)
    c1, c2 = zero(x), zero(x)
    c3 = zero(x)
    res = zero(x)
    gcache = FiniteDiff.GradientCache{Float64, Vector{Float64}, Vector{Float64}, Vector{Float64}, Val(:forward), Float64, Val(false)}(fx, c1, c2, c3)
    FiniteDiff.finite_difference_gradient!(res, _g, x, gcache)
    @test res ≈ _∇g(x)
    x = [2.7, 1.0]
    gcache = @set gcache.fx = _g(x)
    FiniteDiff.finite_difference_gradient!(res, _g, x, gcache)
    @test res ≈ _∇g(x)
end

# Jacobian tests
function iipf(fvec, x)
    fvec[1] = (x[1] + 3) * (x[2]^3 - 7) + 18
    fvec[2] = sin(x[2] * exp(x[1]) - 1)
end
function oopf(x)
    [(x[1] + 3) * (x[2]^3 - 7) + 18,
        sin(x[2] * exp(x[1]) - 1)]
end
x = rand(2);
y = rand(2);
z = copy(x)
iipff(df, x) = !all(x .<= z) ? error() : iipf(df, x)
iipf(y, x)
oopff(x) = !all(x .<= z) ? error() : oopf(x)
J_ref = [[-7 + x[2]^3 3 * (3 + x[1]) * x[2]^2]; [exp(x[1]) * x[2] * cos(1 - exp(x[1]) * x[2]) exp(x[1]) * cos(1 - exp(x[1]) * x[2])]]
J = zero(J_ref)
df = zero(x)
df_ref = diag(J_ref)
epsilon = zero(x)
forward_cache = FiniteDiff.JacobianCache(x, Val{:forward}, eltype(x))
forward_jvp_cache = FiniteDiff.JVPCache(x, Val{:forward})
@test forward_cache.colorvec == 1:length(x)
central_cache = FiniteDiff.JacobianCache(x, Val{:central}, eltype(x))
central_jvp_cache = FiniteDiff.JVPCache(x, Val{:central})
complex_cache = FiniteDiff.JacobianCache(x, Val{:complex}, eltype(x))
f_in = copy(y)
vdir = rand(2)
jvp_ref = J_ref*vdir

@time @testset "Out-of-Place Jacobian StridedArray real-valued tests" begin
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache), J_ref) < 1e-6
    @test err_func(FiniteDiff.finite_difference_jacobian(oopff, x, forward_cache, dir=-1), J_ref) < 1e-6
    @test_throws Any err_func(FiniteDiff.finite_difference_jacobian(oopff, x, forward_cache), J_ref) < 1e-6
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache, relstep=sqrt(eps())), J_ref) < 1e-6
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache, f_in), J_ref) < 1e-6
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, central_cache), J_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, Val{:central}), J_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, complex_cache), J_ref) < 1e-14
end

@time @testset "Out-of-Place JVP StridedArray real-valued tests" begin
    @test err_func(FiniteDiff.finite_difference_jvp(oopf, x, vdir, forward_jvp_cache), jvp_ref) < 1e-6
    @test err_func(FiniteDiff.finite_difference_jvp(oopff, x, vdir, forward_jvp_cache, dir=-1), jvp_ref) < 1e-6
    @test_throws Any err_func(FiniteDiff.finite_difference_jvp(oopff, x, vdir, forward_jvp_cache), jvp_ref) < 1e-6
    @test err_func(FiniteDiff.finite_difference_jvp(oopf, x, vdir, forward_jvp_cache, relstep=sqrt(eps())), jvp_ref) < 1e-6
    @test err_func(FiniteDiff.finite_difference_jvp(oopf, x, vdir, forward_jvp_cache, f_in), jvp_ref) < 1e-6
    @test err_func(FiniteDiff.finite_difference_jvp(oopf, x, vdir, central_jvp_cache), jvp_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_jvp(oopf, x, vdir, Val{:central}), jvp_ref) < 1e-8
end

function test_iipJac(J_ref, args...; kwargs...)
    _J = zero(J_ref)
    FiniteDiff.finite_difference_jacobian!(_J, args...; kwargs...)
    _J
end
@time @testset "inPlace Jacobian StridedArray real-valued tests" begin
    @test err_func(test_iipJac(J_ref, iipf, x, forward_cache), J_ref) < 1e-6
    @test err_func(test_iipJac(J_ref, iipff, x, forward_cache, dir=-1), J_ref) < 1e-6
    @test_throws Any err_func(test_iipJac(J_ref, iipff, x, forward_cache), J_ref) < 1e-6
    @test err_func(test_iipJac(J_ref, iipf, x, forward_cache, relstep=sqrt(eps())), J_ref) < 1e-6
    @test err_func(test_iipJac(J_ref, iipf, x, forward_cache, f_in), J_ref) < 1e-6
    @test err_func(test_iipJac(J_ref, iipf, x, central_cache), J_ref) < 1e-8
    @test err_func(test_iipJac(J_ref, iipf, x, Val{:central}), J_ref) < 1e-8
    @test err_func(test_iipJac(J_ref, iipf, x, complex_cache), J_ref) < 1e-14
end

function test_iipJVP(jvp_ref, args...; kwargs...)
    _jvp = zero(jvp_ref)
    FiniteDiff.finite_difference_jvp!(_jvp, args...; kwargs...)
    _jvp
end

@time @testset "inPlace JVP StridedArray real-valued tests" begin
    @test err_func(test_iipJVP(jvp_ref, iipf, x, vdir, forward_jvp_cache), jvp_ref) < 1e-6
    @test err_func(test_iipJVP(jvp_ref, iipff, x, vdir, forward_jvp_cache, dir=-1), jvp_ref) < 1e-6
    @test_throws Any err_func(test_iipJVP(jvp_ref, iipff, x, vdir, forward_jvp_cache), jvp_ref) < 1e-6
    @test err_func(test_iipJVP(jvp_ref, iipf, x, vdir, forward_jvp_cache, relstep=sqrt(eps())), jvp_ref) < 1e-6
    @test err_func(test_iipJVP(jvp_ref, iipf, x, vdir, forward_jvp_cache, f_in), jvp_ref) < 1e-6
    @test err_func(test_iipJVP(jvp_ref, iipf, x, vdir, central_jvp_cache), jvp_ref) < 1e-8
    @test err_func(test_iipJVP(jvp_ref, iipf, x, vdir, Val{:central}), jvp_ref) < 1e-8
end

function iipf(fvec, x)
    fvec[1] = (im * x[1] + 3) * (x[2]^3 - 7) + 18
    fvec[2] = sin(x[2] * exp(x[1]) - 1)
end
function oopf(x)
    [(im * x[1] + 3) * (x[2]^3 - 7) + 18,
        sin(x[2] * exp(x[1]) - 1)]
end
x = rand(2) + im * rand(2)
y = similar(x)
iipf(y, x)
J_ref = [[im * (-7 + x[2]^3) 3 * (3 + im * x[1]) * x[2]^2]; [exp(x[1]) * x[2] * cos(1 - exp(x[1]) * x[2]) exp(x[1]) * cos(1 - exp(x[1]) * x[2])]]
J = zero(J_ref)
df = zero(x)
df_ref = diag(J_ref)
epsilon = zero(real.(x))
forward_cache = FiniteDiff.JacobianCache(x, Val{:forward}, eltype(x))
central_cache = FiniteDiff.JacobianCache(x, Val{:central}, eltype(x))
f_in = copy(y)

@time @testset "Out-of-Place Jacobian StridedArray f : C^N -> C^N tests" begin
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache), J_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache, relstep=sqrt(eps())), J_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache, f_in), J_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, central_cache), J_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, Val{:central}), J_ref) < 1e-8
end
@time @testset "inPlace Jacobian StridedArray f : C^N -> C^N tests" begin
    @test err_func(test_iipJac(J_ref, iipf, x, forward_cache), J_ref) < 1e-4
    @test err_func(test_iipJac(J_ref, iipf, x, forward_cache, relstep=sqrt(eps())), J_ref) < 1e-4
    @test err_func(test_iipJac(J_ref, iipf, x, forward_cache, f_in), J_ref) < 1e-4
    @test err_func(test_iipJac(J_ref, iipf, x, central_cache), J_ref) < 1e-8
    @test err_func(test_iipJac(J_ref, iipf, x, Val{:central}), J_ref) < 1e-8
end

# Non vector input
x = rand(2, 2)
oopf(x) = x
iipf(fx, x) = (fx .= x)
J_ref = Matrix{Float64}(I, 4, 4)
@time @testset "Jacobian for non-vector inputs" begin
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, Val{:forward}), J_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, Val{:central}), J_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, Val{:complex}), J_ref) < 1e-8
    @test err_func(test_iipJac(J_ref, iipf, x, Val{:forward}, eltype(x), iipf(similar(x), x)), J_ref) < 1e-8
    @test err_func(test_iipJac(J_ref, iipf, x, Val{:central}, eltype(x), iipf(similar(x), x)), J_ref) < 1e-8
    @test err_func(test_iipJac(J_ref, iipf, x, Val{:complex}, eltype(x), iipf(similar(x), x)), J_ref) < 1e-8
end

# Range input for out-of-place function
x = range(rand(), rand(); length=2)
z = copy(x)
y = similar(x)
oopf(x) = @. x^2 + sin(x)
J_ref = [2*x[1]+cos(x[1]) 0.0; 0.0 2*x[2]+cos(x[2])]
J = zero(J_ref)
oopff(x) = !all(x .<= z) ? error() : oopf(x)
epsilon = zero(x)
forward_cache = FiniteDiff.JacobianCache(x, Val{:forward}, eltype(x))
central_cache = FiniteDiff.JacobianCache(x, Val{:central}, eltype(x))
complex_cache = FiniteDiff.JacobianCache(x, Val{:complex}, eltype(x))
f_in = oopf(x)

@time @testset "Out-of-Place Jacobian real-valued tests with range input" begin
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache), J_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_jacobian(oopff, x, forward_cache, dir=-1), J_ref) < 1e-4
    @test_throws Any err_func(FiniteDiff.finite_difference_jacobian(oopff, x, forward_cache), J_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache, relstep=sqrt(eps())), J_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, forward_cache, f_in), J_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, central_cache), J_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, Val{:central}), J_ref) < 1e-8
    @test err_func(FiniteDiff.finite_difference_jacobian(oopf, x, complex_cache), J_ref) < 1e-14
end

# Test default colorvec construction
θ = rand(2)
y0 = rand(1)
cache = FiniteDiff.JacobianCache(copy(θ), copy(y0), copy(y0), Val(:forward))
@test cache.colorvec == 1:length(θ)

# Hessian tests

f(x) = sin(x[1]) + cos(x[2])
x = rand(2)
H_ref = [-sin(x[1]) 0.0; 0.0 -cos(x[2])]
hcache = FiniteDiff.HessianCache(x)
hcache_oop = FiniteDiff.HessianCache(x, Val{:hcentral}, Val{false})
H = similar(H_ref)

@time @testset "Hessian StridedArray f : R^N -> R tests" begin
    @test err_func(FiniteDiff.finite_difference_hessian(f, x), H_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_hessian(f, x, hcache), H_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_hessian(f, x, hcache_oop), H_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_hessian!(H, f, x), H_ref) < 1e-4
    @test err_func(FiniteDiff.finite_difference_hessian!(H, f, x, hcache), H_ref) < 1e-4
end

# Thread safety
# create an an abstract array type that doesn't allow setindex
struct ImmutableVector <: DenseVector{Float64}
    x::Vector{Float64}
end
Base.size(x::ImmutableVector) = size(x.x)
Base.getindex(x::ImmutableVector, i::Integer) = x.x[i]
@testset "thread safety" begin
    @testset "Gradients with diff type $difftype" for difftype in (Val{:forward}, Val{:central}, Val{:complex})
        g = FiniteDiff.finite_difference_gradient(sum, ImmutableVector(ones(2)), difftype)
        @test g ≈ ones(2)
        FiniteDiff.finite_difference_gradient!(g, sum, ImmutableVector(ones(2)), difftype)
        @test g ≈ ones(2)
    end

    @testset "Hessians (only supported diff type is :hcentral)" begin
        H = FiniteDiff.finite_difference_hessian(t -> sum(abs2, t) / 2, ImmutableVector(ones(2)))
        @test H ≈ Matrix(I, 2, 2)
        FiniteDiff.finite_difference_hessian!(parent(H), t -> sum(abs2, t) / 2, ImmutableVector(ones(2)))
        @test H ≈ Matrix(I, 2, 2)
    end

    @testset "Jacobians with diff type $difftype" for difftype in (Val{:forward}, Val{:central}, Val{:complex})
        J = FiniteDiff.finite_difference_jacobian(identity, ImmutableVector(ones(2)), difftype)
        @test J ≈ Matrix(I, 2, 2)
        FiniteDiff.finite_difference_jacobian!(J, (out, in) -> out .= in, ImmutableVector(ones(2)), difftype)
        @test J ≈ Matrix(I, 2, 2)
    end
end

@testset "Hessian Cache test" begin
    # https://github.com/JuliaDiff/FiniteDiff.jl/issues/185
    f(x) = sum(abs2, x)
    x1, x2 = float.(1:4), float.(5:8);
    @test FiniteDiff.finite_difference_hessian(f, x1, FiniteDiff.HessianCache(x1)) == Diagonal(2*ones(4))
    @test FiniteDiff.finite_difference_hessian(f, x1, FiniteDiff.HessianCache(x2)) == Diagonal(2*ones(4))
end

struct NoScalarArray{T, N} <: AbstractArray{T, N}
    data::Array{T, N}
end
const _NSView{T, N} = Union{
    SubArray{T, N, <:NoScalarArray},
    SubArray{T, N, <:Base.ReshapedArray{<:Any, <:Any, <:NoScalarArray}},
    SubArray{T, N, <:SubArray{<:Any, <:Any, <:NoScalarArray}},
    SubArray{T, N, <:Base.ReshapedArray{<:Any, <:Any, <:SubArray{<:Any, <:Any, <:NoScalarArray}}},
}
const _NSWrapped = Union{NoScalarArray, _NSView, Base.ReshapedArray{<:Any, <:Any, <:NoScalarArray},
    Base.ReshapedArray{<:Any, <:Any, <:SubArray{<:Any, <:Any, <:NoScalarArray}},
    Transpose{<:Any, <:NoScalarArray}}
Base.size(a::NoScalarArray) = size(a.data)
Base.IndexStyle(::Type{<:NoScalarArray}) = IndexLinear()
Base.getindex(::NoScalarArray, ::Vararg{Int}) = error("scalar indexing disallowed")
Base.setindex!(::NoScalarArray, v, ::Vararg{Int}) = error("scalar indexing disallowed")
Base.similar(a::NoScalarArray, ::Type{T}, dims::Dims) where {T} = NoScalarArray(similar(a.data, T, dims))
Base.copy(a::NoScalarArray) = NoScalarArray(copy(a.data))
Base.Array(a::NoScalarArray) = Array(a.data)
Base.Array(a::_NSView) = Array(_unwrap_ns(a))
Base.copyto!(dest::NoScalarArray, src::AbstractArray) = (copyto!(dest.data, src); dest)
Base.copyto!(dest::NoScalarArray, src::NoScalarArray) = (copyto!(dest.data, src.data); dest)
Base.copyto!(dest::Array, src::NoScalarArray) = (copyto!(dest, src.data); dest)
Base.copyto!(dest::Array, src::_NSView) = (copyto!(dest, _unwrap_ns(src)); dest)
LinearAlgebra.norm(a::NoScalarArray) = norm(a.data)
Base.BroadcastStyle(::Type{<:_NSWrapped}) = Broadcast.ArrayStyle{NoScalarArray}()
Base.BroadcastStyle(::Broadcast.ArrayStyle{NoScalarArray}, ::Broadcast.DefaultArrayStyle) = Broadcast.ArrayStyle{NoScalarArray}()
Base.BroadcastStyle(::Broadcast.DefaultArrayStyle, ::Broadcast.ArrayStyle{NoScalarArray}) = Broadcast.ArrayStyle{NoScalarArray}()
Base.similar(bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{NoScalarArray}}, ::Type{T}) where {T} =
    NoScalarArray(similar(Array{T}, axes(bc)))
Base.copy(bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{NoScalarArray}}) = begin
    res = copy(_unwrap_ns(bc))
    NoScalarArray(res isa Array ? res : Array(res))
end
ArrayInterface.fast_scalar_indexing(::Type{<:NoScalarArray}) = false

_unwrap_ns(x) = x
_unwrap_ns(::Union{Array, BitArray}) = error("mixed host/device broadcast disallowed")
_unwrap_ns(x::NoScalarArray) = x.data
_unwrap_ns(x::Transpose{<:Any, <:NoScalarArray}) = transpose(x.parent.data)
_unwrap_ns(x::Base.ReshapedArray{<:Any, <:Any, <:NoScalarArray}) = reshape(x.parent.data, size(x))
_unwrap_ns(x::SubArray{<:Any, <:Any, <:NoScalarArray}) = view(x.parent.data, x.indices...)
_unwrap_ns(x::SubArray{<:Any, <:Any, <:Base.ReshapedArray{<:Any, <:Any, <:NoScalarArray}}) =
    view(reshape(x.parent.parent.data, size(x.parent)), x.indices...)
_unwrap_ns(x::SubArray{<:Any, <:Any, <:SubArray{<:Any, <:Any, <:NoScalarArray}}) =
    view(_unwrap_ns(x.parent), x.indices...)
_unwrap_ns(x::Base.ReshapedArray{<:Any, <:Any, <:SubArray{<:Any, <:Any, <:NoScalarArray}}) =
    reshape(_unwrap_ns(x.parent), size(x))
_unwrap_ns(x::SubArray{<:Any, <:Any, <:Base.ReshapedArray{<:Any, <:Any, <:SubArray{<:Any, <:Any, <:NoScalarArray}}}) =
    view(reshape(_unwrap_ns(x.parent.parent), size(x.parent)), x.indices...)
_unwrap_ns(x::Broadcast.Extruded) = Broadcast.Extruded(_unwrap_ns(x.x), x.keeps, x.defaults)
function _unwrap_ns(bc::Broadcast.Broadcasted)
    args = map(_unwrap_ns, bc.args)
    Broadcast.Broadcasted(Broadcast.combine_styles(args...), bc.f, args, bc.axes)
end
Base.copyto!(dest::NoScalarArray, bc::Broadcast.Broadcasted) = (copyto!(dest.data, _unwrap_ns(bc)); dest)
Base.copyto!(dest::NoScalarArray, bc::Broadcast.Broadcasted{<:Broadcast.AbstractArrayStyle{0}}) =
    (copyto!(dest.data, _unwrap_ns(bc)); dest)
Base.copyto!(dest::_NSView, bc::Broadcast.Broadcasted) = (copyto!(_unwrap_ns(dest), _unwrap_ns(bc)); dest)
Base.copyto!(dest::_NSView, src::AbstractArray) = (copyto!(_unwrap_ns(dest), _unwrap_ns(src)); dest)
Base.fill!(a::NoScalarArray, v) = (fill!(a.data, v); a)
Base.fill!(a::_NSView, v) = (fill!(_unwrap_ns(a), v); a)
Base.sum!(dst::Base.ReshapedArray{<:Any, <:Any, <:Union{NoScalarArray, _NSView}}, src::_NSWrapped) =
    (sum!(reshape(_unwrap_ns(dst.parent), size(dst)), _unwrap_ns(src)); dst)
Base.zero(a::NoScalarArray) = NoScalarArray(zero(a.data))
Base.zero(a::_NSView) = NoScalarArray(zero(_unwrap_ns(a)))
function FiniteDiff._batch_decompress_gpu!(
        J::Union{NoScalarArray, _NSView}, sparsity, dF::_NSWrapped,
        rows::NoScalarArray, cols::NoScalarArray, cv::NoScalarArray)
    Jd = _unwrap_ns(J)
    fill!(Jd, false)
    dFd = _unwrap_ns(dF)
    for k in eachindex(rows.data, cols.data)
        c = cv.data[cols.data[k]]
        if c > 0
            r = rows.data[k]
            Jd[r, cols.data[k]] = dFd[r, c]
        end
    end
    nothing
end

@time @testset "Batched Jacobian tests" begin
    fcalls = Ref(0)
    count_oop(f) = X -> (fcalls[] += 1; f(X))
    count_iip(f!) = (FX, X) -> (fcalls[] += 1; f!(FX, X))

    oopf_scalar(v) = [(v[1] + 3) * (v[2]^3 - 7) + 18, sin(v[2] * exp(v[1]) - 1)]
    oopf_batch(X::AbstractMatrix) = stack(oopf_scalar, eachcol(X))
    function iipf_batch!(FX::AbstractMatrix, X::AbstractMatrix)
        for j in axes(X, 2)
            FX[1, j] = (X[1, j] + 3) * (X[2, j]^3 - 7) + 18
            FX[2, j] = sin(X[2, j] * exp(X[1, j]) - 1)
        end
    end

    x = [1.5, 0.7]
    f_in = oopf_scalar(x)
    J_ref = [-7 + x[2]^3 3 * (3 + x[1]) * x[2]^2;
             exp(x[1]) * x[2] * cos(1 - exp(x[1]) * x[2]) exp(x[1]) * cos(1 - exp(x[1]) * x[2])]
    methods = ((Val(:forward), 1e-6), (Val(:central), 1e-8), (Val(:complex), 1e-14))

    @testset "Out-of-place and in-place batch" begin
        J = zero(J_ref)
        for (fdtype, tol) in methods
            fcalls[] = 0
            @test err_func(FiniteDiff.finite_difference_jacobian(count_oop(oopf_batch), x, fdtype; batch = true), J_ref) < tol
            @test fcalls[] == 1

            cache_oop = FiniteDiff.BatchJacobianCache(x, f_in, fdtype; inplace = Val(false))
            fcalls[] = 0
            @test err_func(FiniteDiff.finite_difference_jacobian(count_oop(oopf_batch), x, cache_oop), J_ref) < tol
            @test fcalls[] == 1

            J .= 0; fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J, count_iip(iipf_batch!), x, fdtype; batch = true)
            @test fcalls[] == 1 && err_func(J, J_ref) < tol

            cache_iip = FiniteDiff.BatchJacobianCache(x, f_in, fdtype)
            J .= 0; fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J, count_iip(iipf_batch!), x, cache_iip)
            @test fcalls[] == 1 && err_func(J, J_ref) < tol
        end

        # f_in: cache-less, non-allocating n-column cache, and slicing an (n+1)-column cache.
        fcalls[] = 0
        @test err_func(FiniteDiff.finite_difference_jacobian(
            count_oop(oopf_batch), x, Val(:forward), eltype(x), f_in; batch = true), J_ref) < 1e-6
        @test fcalls[] == 1
        cache_fin = FiniteDiff.BatchJacobianCache(similar(x, 2, 2), similar(x, 2, 2), similar(x, 2), Val(:forward))
        fcalls[] = 0
        @test err_func(FiniteDiff.finite_difference_jacobian(count_oop(oopf_batch), x, cache_fin, f_in), J_ref) < 1e-6
        @test fcalls[] == 1
        cache_nofin = FiniteDiff.BatchJacobianCache(x, f_in, Val(:forward); inplace = Val(false))
        @test err_func(FiniteDiff.finite_difference_jacobian(oopf_batch, x, cache_nofin, f_in), J_ref) < 1e-6

        J .= 0; fcalls[] = 0
        FiniteDiff.finite_difference_jacobian!(J, count_iip(iipf_batch!), x, Val(:forward), eltype(x), f_in; batch = true)
        @test fcalls[] == 1 && err_func(J, J_ref) < 1e-6
        J .= 0; fcalls[] = 0
        FiniteDiff.finite_difference_jacobian!(J, count_iip(iipf_batch!), x, cache_fin, f_in)
        @test fcalls[] == 1 && err_func(J, J_ref) < 1e-6
        @test_throws ArgumentError FiniteDiff.finite_difference_jacobian!(J, iipf_batch!, x, cache_nofin)
    end

    @testset "Matches non-batch" begin
        f_oop(v) = [v[1]^2 + v[2] * v[3], sin(v[1]) + v[3]^2, v[1] * v[2] * v[3]]
        x3 = [2.0, 3.0, 1.5]
        for fdtype in (Val(:forward), Val(:central), Val(:complex))
            @test FiniteDiff.finite_difference_jacobian(f_oop, x3, fdtype) ≈
                FiniteDiff.finite_difference_jacobian(X -> stack(f_oop, eachcol(X)), x3, fdtype; batch = true)
        end
    end

    @testset "Non-square and 1x1 Jacobians" begin
        cases = (
            ([1.3, -0.4], [2 * 1.3 0.0; -0.4 1.3; 0.0 cos(-0.4)],
                (FX, X) -> (@. FX[1, :] = X[1, :]^2; @. FX[2, :] = X[1, :] * X[2, :]; @. FX[3, :] = sin(X[2, :]))),
            ([1.2, 2.5, -0.7], [1.0 -0.7 2.5; 2 * 1.2 0.0 -1.0],
                (FX, X) -> (@. FX[1, :] = X[1, :] + X[2, :] * X[3, :]; @. FX[2, :] = X[1, :]^2 - X[3, :])),
            ([2.0], fill(12.0, 1, 1), (FX, X) -> (@. FX = X^3)),
        )
        for (xi, Jri, fi!) in cases
            m = size(Jri, 1)
            fo = X -> (FX = similar(X, m, size(X, 2)); fi!(FX, X); FX)
            for (fdtype, tol) in methods
                Jo = FiniteDiff.finite_difference_jacobian(fo, xi, fdtype; batch = true)
                @test size(Jo) == size(Jri) && err_func(Jo, Jri) < tol
                Ji = zeros(size(Jri))
                FiniteDiff.finite_difference_jacobian!(Ji, fi!, xi, fdtype; batch = true)
                @test err_func(Ji, Jri) < tol
                cache = FiniteDiff.BatchJacobianCache(xi, zeros(m), fdtype)
                Ji .= 0
                FiniteDiff.finite_difference_jacobian!(Ji, fi!, xi, cache)
                @test err_func(Ji, Jri) < tol
            end
        end
    end

    @testset "Different returntype (ComplexF64 from Float64)" begin
        function fc_iip!(FX::AbstractMatrix, X::AbstractMatrix)
            @. FX[1, :] = exp(im * X[1, :] + X[2, :])
            @. FX[2, :] = X[1, :]^2 + im * X[2, :]
        end
        fc_oop(X::AbstractMatrix) = (FX = similar(X, ComplexF64, 2, size(X, 2)); fc_iip!(FX, X); FX)
        xc = [0.7, 1.1]
        Jc_ref = [im * exp(im * xc[1] + xc[2]) exp(im * xc[1] + xc[2]); 2xc[1] im]
        for (fdtype, tol) in ((Val(:forward), 1e-6), (Val(:central), 1e-8))
            Jc = FiniteDiff.finite_difference_jacobian(fc_oop, xc, fdtype, ComplexF64; batch = true)
            @test eltype(Jc) == ComplexF64 && err_func(Jc, Jc_ref) < tol
            Jc_i = zeros(ComplexF64, 2, 2)
            FiniteDiff.finite_difference_jacobian!(Jc_i, fc_iip!, xc, fdtype, ComplexF64; batch = true)
            @test err_func(Jc_i, Jc_ref) < tol
        end
        @test_throws ErrorException FiniteDiff.BatchJacobianCache(xc, Val(:complex), ComplexF64)
    end

    @testset "Sparsity, colorvec, and jac_prototype" begin
        function stencil_iip!(FX::AbstractMatrix, X::AbstractMatrix)
            N = size(X, 1)
            for j in axes(X, 2)
                FX[1, j] = -2X[1, j] + X[2, j]
                for i in 2:(N - 1)
                    FX[i, j] = X[i - 1, j] - 2X[i, j] + X[i + 1, j]
                end
                FX[N, j] = X[N - 1, j] - 2X[N, j]
            end
        end
        stencil_oop(X::AbstractMatrix) = (FX = similar(X); stencil_iip!(FX, X); FX)
        N = 12
        xs = collect(range(0.5, 2.0; length = N))
        J_dense_ref = Matrix(Tridiagonal(fill(1.0, N - 1), fill(-2.0, N), fill(1.0, N - 1)))
        spJ = sparse(J_dense_ref)
        triJ = Tridiagonal(similar(xs, N - 1), similar(xs, N), similar(xs, N - 1))
        colorvec = repeat(1:3, N ÷ 3)

        for fdtype in (Val(:forward), Val(:central), Val(:complex))
            fcalls[] = 0
            Jo = FiniteDiff.finite_difference_jacobian(
                count_oop(stencil_oop), xs, fdtype; colorvec, sparsity = spJ, jac_prototype = spJ, batch = true)
            @test fcalls[] == 1 && Jo isa SparseMatrixCSC && Jo ≈ spJ

            Ji = similar(spJ); fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(
                Ji, count_iip(stencil_iip!), xs, fdtype; colorvec, sparsity = spJ, batch = true)
            @test fcalls[] == 1 && Ji ≈ spJ

            cache_sp = FiniteDiff.BatchJacobianCache(xs, xs, fdtype; colorvec, sparsity = spJ)
            Ji .= 0; fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(Ji, count_iip(stencil_iip!), xs, cache_sp)
            @test fcalls[] == 1 && Ji ≈ spJ

            J_tri = similar(triJ); fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J_tri, count_iip(stencil_iip!), xs, fdtype; colorvec, batch = true)
            @test fcalls[] == 1 && J_tri ≈ J_dense_ref
        end

        J_mask = zeros(N, N); fcalls[] = 0
        FiniteDiff.finite_difference_jacobian!(
            J_mask, count_iip(stencil_iip!), xs, Val(:forward); colorvec, sparsity = Int.(J_dense_ref .!= 0), batch = true)
        @test fcalls[] == 1 && J_mask ≈ J_dense_ref
        J_proto = FiniteDiff.finite_difference_jacobian(stencil_oop, xs, Val(:forward); jac_prototype = spJ, batch = true)
        @test J_proto isa SparseMatrixCSC && J_proto ≈ spJ
    end

    @testset "No scalar indexing (GPU-style array)" begin
        x_ns = NoScalarArray(copy(x))
        @test_throws ErrorException x_ns[1]
        @test_throws ErrorException (x_ns[1] = 0.0)
        oopf_ns(X::_NSWrapped) = NoScalarArray(oopf_batch(_unwrap_ns(X)))
        iipf_ns!(FX::_NSWrapped, X::_NSWrapped) = iipf_batch!(_unwrap_ns(FX), _unwrap_ns(X))

        for (fdtype, tol) in methods
            fcalls[] = 0
            Jo = FiniteDiff.finite_difference_jacobian(count_oop(oopf_ns), x_ns, fdtype; batch = true)
            @test fcalls[] == 1 && Jo isa NoScalarArray && err_func(Array(Jo), J_ref) < tol

            cache_oop = FiniteDiff.BatchJacobianCache(x_ns, x_ns, fdtype; inplace = Val(false))
            fcalls[] = 0
            Joc = FiniteDiff.finite_difference_jacobian(count_oop(oopf_ns), x_ns, cache_oop)
            @test fcalls[] == 1 && Joc isa NoScalarArray && err_func(Array(Joc), J_ref) < tol

            J_ns = NoScalarArray(zeros(2, 2)); fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J_ns, count_iip(iipf_ns!), x_ns, fdtype; batch = true)
            @test fcalls[] == 1 && err_func(Array(J_ns), J_ref) < tol

            cache_iip = FiniteDiff.BatchJacobianCache(x_ns, x_ns, fdtype)
            J_ns .= 0; fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J_ns, count_iip(iipf_ns!), x_ns, cache_iip)
            @test fcalls[] == 1 && err_func(Array(J_ns), J_ref) < tol
        end

        # Verify mixed host/device broadcasts are rejected and colored sparse batch avoids them.
        @test_throws ErrorException (x_ns .+ [1.0, 2.0])
        @test_throws ErrorException (x_ns .* BitVector([true, false]))

        function stencil_ns_iip!(FX::_NSWrapped, X::_NSWrapped)
            FXd = _unwrap_ns(FX)
            Xd = _unwrap_ns(X)
            N = size(Xd, 1)
            for j in axes(Xd, 2)
                FXd[1, j] = -2Xd[1, j] + Xd[2, j]
                for i in 2:(N - 1)
                    FXd[i, j] = Xd[i - 1, j] - 2Xd[i, j] + Xd[i + 1, j]
                end
                FXd[N, j] = Xd[N - 1, j] - 2Xd[N, j]
            end
        end
        stencil_ns_oop(X::_NSWrapped) = (FX = similar(X); stencil_ns_iip!(FX, X); FX)
        N_ns = 12
        xs_ns = NoScalarArray(collect(range(0.5, 2.0; length = N_ns)))
        J_ns_sp_ref = Matrix(Tridiagonal(fill(1.0, N_ns - 1), fill(-2.0, N_ns), fill(1.0, N_ns - 1)))
        spJ_ns = sparse(J_ns_sp_ref)
        cv_cpu = repeat(1:3, N_ns ÷ 3)
        for (fdtype, tol) in methods
            fcalls[] = 0
            Jo_sp = FiniteDiff.finite_difference_jacobian(
                count_oop(stencil_ns_oop), xs_ns, fdtype;
                colorvec = cv_cpu, sparsity = spJ_ns, jac_prototype = spJ_ns, batch = true)
            @test fcalls[] == 1 && Jo_sp isa SparseMatrixCSC && err_func(Matrix(Jo_sp), J_ns_sp_ref) < tol

            # Device J + sparsity (exercises !fast_idx sparse branches in Core)
            Jo_dev_sp = FiniteDiff.finite_difference_jacobian(
                count_oop(stencil_ns_oop), xs_ns, fdtype;
                colorvec = cv_cpu, sparsity = spJ_ns, jac_prototype = NoScalarArray(zeros(N_ns, N_ns)), batch = true)
            @test Jo_dev_sp isa NoScalarArray && err_func(Array(Jo_dev_sp), J_ns_sp_ref) < tol

            Ji_sp = similar(spJ_ns)
            fill!(Ji_sp.nzval, 0.0)
            fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(
                Ji_sp, count_iip(stencil_ns_iip!), xs_ns, fdtype;
                colorvec = cv_cpu, sparsity = spJ_ns, batch = true)
            @test fcalls[] == 1 && err_func(Matrix(Ji_sp), J_ns_sp_ref) < tol

            Ji_dev_sp = NoScalarArray(zeros(N_ns, N_ns))
            FiniteDiff.finite_difference_jacobian!(
                Ji_dev_sp, count_iip(stencil_ns_iip!), xs_ns, fdtype;
                colorvec = cv_cpu, sparsity = spJ_ns, batch = true)
            @test err_func(Array(Ji_dev_sp), J_ns_sp_ref) < tol

            # Host J + device FX (dense, exercises host-J/device-FX branch in Core)
            J_host_d = zeros(2, 2)
            FiniteDiff.finite_difference_jacobian!(J_host_d, count_iip(iipf_ns!), x_ns, fdtype; batch = true)
            @test err_func(J_host_d, J_ref) < tol

            # Host SubArray J + device FX (dense)
            J_host_big = zeros(4, 4)
            J_host_sub = @view J_host_big[1:2, 1:2]
            FiniteDiff.finite_difference_jacobian!(J_host_sub, count_iip(iipf_ns!), x_ns, fdtype; batch = true)
            @test err_func(J_host_sub, J_ref) < tol

            # Wrongly shaped larger host J throws DimensionMismatch
            @test_throws DimensionMismatch FiniteDiff.finite_difference_jacobian!(
                zeros(2, 4), count_iip(iipf_ns!), x_ns, fdtype; batch = true)
            cache_ns_22 = FiniteDiff.BatchJacobianCache(x_ns, x_ns, fdtype)
            @test_throws DimensionMismatch FiniteDiff.finite_difference_jacobian!(
                zeros(4, 2), count_iip(iipf_ns!), x_ns, cache_ns_22)

            # Host J + device DenseMatrix sparsity
            sp_ns_dense = NoScalarArray(copy(J_ns_sp_ref))
            J_host_sp = zeros(N_ns, N_ns)
            FiniteDiff.finite_difference_jacobian!(
                J_host_sp, count_iip(stencil_ns_iip!), xs_ns, fdtype;
                colorvec = cv_cpu, sparsity = sp_ns_dense, batch = true)
            @test err_func(J_host_sp, J_ns_sp_ref) < tol
        end

        # Wrapped cache reuse with f_in (OOP, IIP device J, IIP host J)
        f_in_ns = NoScalarArray(copy(f_in))
        cache_ns_oop = FiniteDiff.BatchJacobianCache(x_ns, f_in_ns, Val(:forward); inplace = Val(false))
        @test err_func(Array(FiniteDiff.finite_difference_jacobian(oopf_ns, x_ns, cache_ns_oop, f_in_ns)), J_ref) < 1e-6
        cache_ns_iip = FiniteDiff.BatchJacobianCache(x_ns, f_in_ns, Val(:forward))
        J_ns_d = NoScalarArray(zeros(2, 2))
        FiniteDiff.finite_difference_jacobian!(J_ns_d, iipf_ns!, x_ns, cache_ns_iip, f_in_ns)
        @test err_func(Array(J_ns_d), J_ref) < 1e-6
        J_h_d = zeros(2, 2)
        FiniteDiff.finite_difference_jacobian!(J_h_d, iipf_ns!, x_ns, cache_ns_iip, f_in_ns)
        @test err_func(J_h_d, J_ref) < 1e-6

        # 2D and view NoScalarArray with CPU colorvec + sparsity
        x_ns_2d = NoScalarArray([1.0 2.0; 3.0 4.0])
        sp_2d = sparse(1:4, 1:4, ones(4), 4, 4)
        J_2d_ref = Matrix(Diagonal(2 .* vec(x_ns_2d.data)))
        J_2d_h = zeros(4, 4)
        FiniteDiff.finite_difference_jacobian!(
            J_2d_h, (FX, X) -> copyto!(FX.data, X.data .^ 2), x_ns_2d, Val(:central);
            colorvec = fill(1, 4), sparsity = sp_2d, batch = true)
        @test err_func(J_2d_h, J_2d_ref) < 1e-8

        xs_ns_big = NoScalarArray(vcat(xs_ns.data, zeros(N_ns)))
        xs_ns_view = @view xs_ns_big[1:N_ns]
        J_v_h = zeros(N_ns, N_ns)
        FiniteDiff.finite_difference_jacobian!(
            J_v_h, stencil_ns_iip!, xs_ns_view, Val(:forward);
            colorvec = cv_cpu, sparsity = spJ_ns, batch = true)
        @test err_func(J_v_h, J_ns_sp_ref) < 1e-6
    end

    @testset "Cache reuse safety and zero allocations" begin
        function measure_iip_allocs(J, f::F, x, cache) where {F}
            FiniteDiff.finite_difference_jacobian!(J, f, x, cache)
            @allocated FiniteDiff.finite_difference_jacobian!(J, f, x, cache)
        end
        J = zeros(2, 2)
        for (fdtype, tol) in methods
            cache = FiniteDiff.BatchJacobianCache(x, f_in, fdtype)
            fill!(cache.X, 1e10)
            cache.FX !== nothing && fill!(cache.FX, 1e10)
            cache.epsilons !== nothing && fill!(cache.epsilons, 1e10)
            FiniteDiff.finite_difference_jacobian!(J, iipf_batch!, x, cache)
            @test err_func(J, J_ref) < tol
            @test measure_iip_allocs(J, iipf_batch!, x, cache) == 0
        end

        # Reusing one cache across coloring/sparsity changes leaves x untouched.
        x_sw = [1.0, 2.0, 3.0]
        x_sw_orig = copy(x_sw)
        J_sw_ref = Diagonal(2 .* x_sw)
        sp_diag = sparse(1:3, 1:3, ones(3), 3, 3)
        sq_iip!(FX, X) = (@. FX = X^2)
        sq_oop(X) = X .^ 2
        cache_sw = FiniteDiff.BatchJacobianCache(x_sw, x_sw, Val(:central))
        J_sw = zeros(3, 3)
        for (cv, sp) in ((1:3, nothing), (fill(1, 3), sp_diag), (1:3, nothing))
            fill!(J_sw, 0.0)
            FiniteDiff.finite_difference_jacobian!(J_sw, sq_iip!, x_sw, cache_sw;
                colorvec = cv, sparsity = sp)
            @test J_sw ≈ J_sw_ref
            @test x_sw == x_sw_orig
        end

        # epsilons validation and slicing independent of size(X, 2) == ncols_needed
        @test_throws ArgumentError FiniteDiff.BatchJacobianCache(
            similar(x_sw, 3, 4), similar(x_sw, 3, 4), nothing, Val(:forward))
        @test_throws ArgumentError FiniteDiff.BatchJacobianCache(
            similar(x_sw, 3, 6), similar(x_sw, 3, 6), nothing, Val(:central))
        cache_fin3 = FiniteDiff.BatchJacobianCache(
            similar(x_sw, 3, 3), similar(x_sw, 3, 3), similar(x_sw, 3), Val(:forward))
        fill!(J_sw, 0.0)
        FiniteDiff.finite_difference_jacobian!(J_sw, sq_iip!, x_sw, cache_fin3;
            colorvec = [1, 2, 2], sparsity = sp_diag)
        @test J_sw ≈ J_sw_ref
        @test FiniteDiff.finite_difference_jacobian(sq_oop, x_sw, cache_fin3;
            colorvec = [1, 2, 2], sparsity = sp_diag) ≈ J_sw_ref
        cache_c1 = FiniteDiff.BatchJacobianCache(x_sw, x_sw, Val(:forward);
            colorvec = [1, 1, 1], sparsity = sp_diag)
        @test_throws DimensionMismatch FiniteDiff.finite_difference_jacobian!(
            J_sw, sq_iip!, x_sw, cache_c1, sq_oop(x_sw); colorvec = [1, 2, 2], sparsity = sp_diag)
        cache_cx_eps = FiniteDiff.BatchJacobianCache(
            zeros(ComplexF64, 3, 3), zeros(ComplexF64, 3, 3), zeros(1), Val(:complex))
        fill!(J_sw, 0.0)
        FiniteDiff.finite_difference_jacobian!(J_sw, sq_iip!, x_sw, cache_cx_eps)
        @test J_sw ≈ J_sw_ref

        # NaN-poisoned cache reuse (dense and sparse, all fdtypes)
        for (fdtype, tol) in methods
            cache_d = FiniteDiff.BatchJacobianCache(x, f_in, fdtype)
            fill!(cache_d.X, NaN)
            fill!(cache_d.FX, NaN)
            cache_d.epsilons !== nothing && fill!(cache_d.epsilons, NaN)
            fill!(J, NaN)
            FiniteDiff.finite_difference_jacobian!(J, iipf_batch!, x, cache_d)
            @test err_func(J, J_ref) < tol

            cache_sp_nan = FiniteDiff.BatchJacobianCache(x_sw, x_sw, fdtype; colorvec = fill(1, 3), sparsity = sp_diag)
            fill!(cache_sp_nan.X, NaN)
            fill!(cache_sp_nan.FX, NaN)
            cache_sp_nan.epsilons !== nothing && fill!(cache_sp_nan.epsilons, NaN)
            fill!(J_sw, NaN)
            FiniteDiff.finite_difference_jacobian!(J_sw, sq_iip!, x_sw, cache_sp_nan)
            @test err_func(J_sw, J_sw_ref) < tol

            # Zero allocations for CPU cached colored sparse batched Jacobian
            J_sp_alloc = similar(sp_diag)
            cache_sp_alloc = FiniteDiff.BatchJacobianCache(x_sw, x_sw, fdtype;
                colorvec = fill(1, 3), sparsity = sp_diag)
            @test measure_iip_allocs(J_sp_alloc, sq_iip!, x_sw, cache_sp_alloc) == 0
        end
    end

    @testset "Matrix x, SVector x, and dir = -1" begin
        xm = [1.5 0.7; -0.3 2.0]
        Jmat_ref = Diagonal(2 .* vec(xm))
        @test FiniteDiff.finite_difference_jacobian(X -> X.^2 .+ 1.0, xm, Val(:central); batch = true) ≈ Jmat_ref
        Jmat = zeros(4, 4)
        FiniteDiff.finite_difference_jacobian!(Jmat, (FX, X) -> (@. FX = X^2 + 1.0), xm, Val(:central); batch = true)
        @test Jmat ≈ Jmat_ref

        @test err_func(FiniteDiff.finite_difference_jacobian(oopf_batch, SVector(1.5, 0.7), Val(:forward); batch = true), J_ref) < 1e-6

        f_dom_oop(X) = (any(>(1.5), view(X, 1, :)) && error("out of domain"); oopf_batch(X))
        f_dom_iip!(FX, X) = (any(>(1.5), view(X, 1, :)) && error("out of domain"); iipf_batch!(FX, X))
        @test_throws ErrorException FiniteDiff.finite_difference_jacobian(f_dom_oop, x, Val(:forward); batch = true)
        @test err_func(FiniteDiff.finite_difference_jacobian(f_dom_oop, x, Val(:forward); dir = -1, batch = true), J_ref) < 1e-6
        J_dir = zeros(2, 2)
        FiniteDiff.finite_difference_jacobian!(J_dir, f_dom_iip!, x, Val(:forward); dir = -1, batch = true)
        @test err_func(J_dir, J_ref) < 1e-6
    end

    @testset "Type stability (@inferred)" begin
        g_vec(v) = v.^2 .- 2
        g_bat(X::AbstractMatrix) = X.^2 .- 2
        x_inf = [1.0, 2.0, 3.0]
        J_inf_ref = Diagonal(2 .* x_inf)
        for fdtype in (Val(:forward), Val(:central), Val(:complex))
            @test (@inferred FiniteDiff.finite_difference_jacobian(g_vec, x_inf, fdtype)) ≈ J_inf_ref
            @test (@inferred FiniteDiff.finite_difference_jacobian(g_bat, x_inf, fdtype; batch = true)) ≈ J_inf_ref
            cache = FiniteDiff.BatchJacobianCache(x_inf, x_inf, fdtype; inplace = Val(false))
            @test (@inferred FiniteDiff.finite_difference_jacobian(g_bat, x_inf, cache)) ≈ J_inf_ref
        end
    end
end
