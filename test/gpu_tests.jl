using CUDA
using FiniteDiff
using LinearAlgebra
using SparseArrays
using Test

@assert CUDA.functional()
CUDA.allowscalar(false)

err_func(a, b) = maximum(abs.(a .- b))

function gpu_dense_oop(X::AbstractMatrix)
    x1 = @view X[1:1, :]
    x2 = @view X[2:2, :]
    y1 = (x1 .+ 3) .* (x2 .^ 3 .- 7) .+ 18
    y2 = sin.(x2 .* exp.(x1) .- 1)
    vcat(y1, y2)
end

function gpu_dense_iip!(FX::AbstractMatrix, X::AbstractMatrix)
    x1 = @view X[1, :]
    x2 = @view X[2, :]
    y1 = @view FX[1, :]
    y2 = @view FX[2, :]
    @. y1 = (x1 + 3) * (x2^3 - 7) + 18
    @. y2 = sin(x2 * exp(x1) - 1)
    nothing
end

function gpu_stencil_iip!(FX::AbstractMatrix, X::AbstractMatrix)
    N = size(X, 1)
    interior = @view FX[2:(N - 1), :]
    left = @view X[1:(N - 2), :]
    center = @view X[2:(N - 1), :]
    right = @view X[3:N, :]
    @. interior = left - 2 * center + right
    first_row = @view FX[1, :]
    last_row = @view FX[N, :]
    @. first_row = -2 * @view(X[1, :]) + @view(X[2, :])
    @. last_row = @view(X[N - 1, :]) - 2 * @view(X[N, :])
    nothing
end

gpu_stencil_oop(X::AbstractMatrix) = (FX = similar(X); gpu_stencil_iip!(FX, X); FX)

@testset "CUDA batched Jacobians (allowscalar = false)" begin
    fcalls = Ref(0)
    count_oop(f) = X -> (fcalls[] += 1; f(X))
    count_iip(f!) = (FX, X) -> (fcalls[] += 1; f!(FX, X))

    x_cpu = [1.5, 0.7]
    x_cu = CuArray(x_cpu)
    f_in_cu = CuArray([(x_cpu[1] + 3) * (x_cpu[2]^3 - 7) + 18,
                       sin(x_cpu[2] * exp(x_cpu[1]) - 1)])
    J_ref = [-7 + x_cpu[2]^3 3 * (3 + x_cpu[1]) * x_cpu[2]^2;
             exp(x_cpu[1]) * x_cpu[2] * cos(1 - exp(x_cpu[1]) * x_cpu[2]) exp(x_cpu[1]) * cos(1 - exp(x_cpu[1]) * x_cpu[2])]
    methods = ((Val(:forward), 1e-6), (Val(:central), 1e-8), (Val(:complex), 1e-13))

    @testset "Dense batch" begin
        for (fdtype, tol) in methods
            fcalls[] = 0
            Jo = FiniteDiff.finite_difference_jacobian(count_oop(gpu_dense_oop), x_cu, fdtype; batch = true)
            @test fcalls[] == 1 && Jo isa CuMatrix && err_func(Array(Jo), J_ref) < tol

            cache_oop = FiniteDiff.BatchJacobianCache(x_cu, f_in_cu, fdtype; inplace = Val(false))
            fill!(cache_oop.X, 1e10)
            cache_oop.epsilons !== nothing && fill!(cache_oop.epsilons, 1e10)
            fcalls[] = 0
            Joc = FiniteDiff.finite_difference_jacobian(count_oop(gpu_dense_oop), x_cu, cache_oop)
            @test fcalls[] == 1 && Joc isa CuMatrix && err_func(Array(Joc), J_ref) < tol

            # Device result storage (CuMatrix)
            J_dev = CUDA.zeros(Float64, 2, 2)
            fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J_dev, count_iip(gpu_dense_iip!), x_cu, fdtype; batch = true)
            @test fcalls[] == 1 && err_func(Array(J_dev), J_ref) < tol

            cache_iip = FiniteDiff.BatchJacobianCache(x_cu, f_in_cu, fdtype)
            fill!(cache_iip.X, 1e10)
            fill!(cache_iip.FX, 1e10)
            cache_iip.epsilons !== nothing && fill!(cache_iip.epsilons, 1e10)
            fill!(J_dev, 0.0)
            fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J_dev, count_iip(gpu_dense_iip!), x_cu, cache_iip)
            @test fcalls[] == 1 && err_func(Array(J_dev), J_ref) < tol

            # Host result storage (Matrix and SubArray)
            J_host = zeros(Float64, 2, 2)
            fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J_host, count_iip(gpu_dense_iip!), x_cu, fdtype; batch = true)
            @test fcalls[] == 1 && err_func(J_host, J_ref) < tol

            J_host_big = zeros(Float64, 4, 4)
            J_host_sub = @view J_host_big[1:2, 1:2]
            fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J_host_sub, count_iip(gpu_dense_iip!), x_cu, fdtype; batch = true)
            @test fcalls[] == 1 && err_func(J_host_sub, J_ref) < tol

            fill!(J_host, 0.0)
            fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(J_host, count_iip(gpu_dense_iip!), x_cu, cache_iip)
            @test fcalls[] == 1 && err_func(J_host, J_ref) < tol
        end

        # Forward with precomputed f_in (both cache-less and cached)
        fcalls[] = 0
        Jo_fin = FiniteDiff.finite_difference_jacobian(
            count_oop(gpu_dense_oop), x_cu, Val(:forward), eltype(x_cu), f_in_cu; batch = true)
        @test fcalls[] == 1 && Jo_fin isa CuMatrix && err_func(Array(Jo_fin), J_ref) < 1e-6

        cache_fin = FiniteDiff.BatchJacobianCache(
            similar(x_cu, 2, 2), similar(x_cu, 2, 2), similar(x_cu, 2), Val(:forward))
        fill!(cache_fin.X, 1e10)
        fill!(cache_fin.FX, 1e10)
        fill!(cache_fin.epsilons, 1e10)
        fcalls[] = 0
        Jo_fin_c = FiniteDiff.finite_difference_jacobian(count_oop(gpu_dense_oop), x_cu, cache_fin, f_in_cu)
        @test fcalls[] == 1 && Jo_fin_c isa CuMatrix && err_func(Array(Jo_fin_c), J_ref) < 1e-6

        J_dev = CUDA.zeros(Float64, 2, 2)
        fcalls[] = 0
        FiniteDiff.finite_difference_jacobian!(
            J_dev, count_iip(gpu_dense_iip!), x_cu, Val(:forward), eltype(x_cu), f_in_cu; batch = true)
        @test fcalls[] == 1 && err_func(Array(J_dev), J_ref) < 1e-6

        fill!(J_dev, 0.0)
        fcalls[] = 0
        FiniteDiff.finite_difference_jacobian!(J_dev, count_iip(gpu_dense_iip!), x_cu, cache_fin, f_in_cu)
        @test fcalls[] == 1 && err_func(Array(J_dev), J_ref) < 1e-6

        J_host = zeros(Float64, 2, 2)
        fcalls[] = 0
        FiniteDiff.finite_difference_jacobian!(J_host, count_iip(gpu_dense_iip!), x_cu, cache_fin, f_in_cu)
        @test fcalls[] == 1 && err_func(J_host, J_ref) < 1e-6
    end

    @testset "Colored sparse stencil batch" begin
        N = 12
        xs_cpu = collect(range(0.5, 2.0; length = N))
        xs_cu = CuArray(xs_cpu)
        f_in_st_cu = gpu_stencil_oop(reshape(xs_cu, N, 1))[:, 1]
        J_dense_ref = Matrix(Tridiagonal(fill(1.0, N - 1), fill(-2.0, N), fill(1.0, N - 1)))
        spJ = sparse(J_dense_ref)
        spJ_cu = CuArray(J_dense_ref)
        cv_cpu = repeat(1:3, N ÷ 3)
        cv_cu = CuArray(cv_cpu)

        for (cv_label, cv) in (("cpu colorvec", cv_cpu), ("gpu colorvec", cv_cu))
            @testset "$cv_label" begin
                for (fdtype, tol) in methods
                    # OOP -> host SparseMatrixCSC result
                    fcalls[] = 0
                    Jo_sp = FiniteDiff.finite_difference_jacobian(
                        count_oop(gpu_stencil_oop), xs_cu, fdtype;
                        colorvec = cv, sparsity = spJ, jac_prototype = spJ, batch = true)
                    @test fcalls[] == 1 && Jo_sp isa SparseMatrixCSC && err_func(Matrix(Jo_sp), J_dense_ref) < tol

                    # OOP -> device CuMatrix result
                    fcalls[] = 0
                    Jo_dev = FiniteDiff.finite_difference_jacobian(
                        count_oop(gpu_stencil_oop), xs_cu, fdtype;
                        colorvec = cv, sparsity = spJ, jac_prototype = CUDA.zeros(Float64, N, N), batch = true)
                    @test fcalls[] == 1 && Jo_dev isa CuMatrix && err_func(Array(Jo_dev), J_dense_ref) < tol

                    # OOP with device sparsity mask -> device CuMatrix result
                    fcalls[] = 0
                    Jo_dev_sp = FiniteDiff.finite_difference_jacobian(
                        count_oop(gpu_stencil_oop), xs_cu, fdtype;
                        colorvec = cv, sparsity = spJ_cu, jac_prototype = CUDA.zeros(Float64, N, N), batch = true)
                    @test fcalls[] == 1 && Jo_dev_sp isa CuMatrix && err_func(Array(Jo_dev_sp), J_dense_ref) < tol

                    # IIP -> host SparseMatrixCSC result (cache-less & cached)
                    Ji_sp = similar(spJ)
                    fill!(Ji_sp.nzval, 0.0)
                    fcalls[] = 0
                    FiniteDiff.finite_difference_jacobian!(
                        Ji_sp, count_iip(gpu_stencil_iip!), xs_cu, fdtype;
                        colorvec = cv, sparsity = spJ, batch = true)
                    @test fcalls[] == 1 && err_func(Matrix(Ji_sp), J_dense_ref) < tol

                    cache_sp = FiniteDiff.BatchJacobianCache(xs_cu, xs_cu, fdtype; colorvec = cv, sparsity = spJ)
                    fill!(cache_sp.X, 1e10)
                    fill!(cache_sp.FX, 1e10)
                    cache_sp.epsilons !== nothing && fill!(cache_sp.epsilons, 1e10)
                    fill!(Ji_sp.nzval, 0.0)
                    fcalls[] = 0
                    FiniteDiff.finite_difference_jacobian!(Ji_sp, count_iip(gpu_stencil_iip!), xs_cu, cache_sp)
                    @test fcalls[] == 1 && err_func(Matrix(Ji_sp), J_dense_ref) < tol

                    # IIP -> device CuMatrix result (cache-less & cached, host & device sparsity)
                    Ji_dev = CUDA.zeros(Float64, N, N)
                    fcalls[] = 0
                    FiniteDiff.finite_difference_jacobian!(
                        Ji_dev, count_iip(gpu_stencil_iip!), xs_cu, fdtype;
                        colorvec = cv, sparsity = spJ, batch = true)
                    @test fcalls[] == 1 && err_func(Array(Ji_dev), J_dense_ref) < tol

                    fill!(Ji_dev, 0.0)
                    fcalls[] = 0
                    FiniteDiff.finite_difference_jacobian!(Ji_dev, count_iip(gpu_stencil_iip!), xs_cu, cache_sp)
                    @test fcalls[] == 1 && err_func(Array(Ji_dev), J_dense_ref) < tol

                    fill!(Ji_dev, 0.0)
                    fcalls[] = 0
                    FiniteDiff.finite_difference_jacobian!(
                        Ji_dev, count_iip(gpu_stencil_iip!), xs_cu, fdtype;
                        colorvec = cv, sparsity = spJ_cu, batch = true)
                    @test fcalls[] == 1 && err_func(Array(Ji_dev), J_dense_ref) < tol
                end

                # Forward with precomputed f_in on colored stencil
                cache_st_fin = FiniteDiff.BatchJacobianCache(
                    similar(xs_cu, N, 3), similar(xs_cu, N, 3), similar(xs_cu, 3), Val(:forward);
                    colorvec = cv, sparsity = spJ)
                fill!(cache_st_fin.X, 1e10)
                fill!(cache_st_fin.FX, 1e10)
                fill!(cache_st_fin.epsilons, 1e10)
                Ji_sp = similar(spJ)
                fill!(Ji_sp.nzval, 0.0)
                fcalls[] = 0
                FiniteDiff.finite_difference_jacobian!(
                    Ji_sp, count_iip(gpu_stencil_iip!), xs_cu, cache_st_fin, f_in_st_cu)
                @test fcalls[] == 1 && err_func(Matrix(Ji_sp), J_dense_ref) < 1e-6

                Ji_dev = CUDA.zeros(Float64, N, N)
                fcalls[] = 0
                FiniteDiff.finite_difference_jacobian!(
                    Ji_dev, count_iip(gpu_stencil_iip!), xs_cu, cache_st_fin, f_in_st_cu)
                @test fcalls[] == 1 && err_func(Array(Ji_dev), J_dense_ref) < 1e-6
            end
        end

        # Host J + device DenseMatrix sparsity across all fdtypes
        for (fdtype, tol) in methods
            J_host_sp = zeros(Float64, N, N)
            fcalls[] = 0
            FiniteDiff.finite_difference_jacobian!(
                J_host_sp, count_iip(gpu_stencil_iip!), xs_cu, fdtype;
                colorvec = cv_cpu, sparsity = spJ_cu, batch = true)
            @test fcalls[] == 1 && err_func(J_host_sp, J_dense_ref) < tol
        end

        # Non-contiguous device J view + sparsity, strided device x view + CPU colorvec,
        # and non-contiguous cache.X view
        J_big = CUDA.zeros(Float64, N + 2, N + 2)
        J_view = @view J_big[2:(N + 1), 2:(N + 1)]
        FiniteDiff.finite_difference_jacobian!(
            J_view, gpu_stencil_iip!, xs_cu, Val(:forward);
            colorvec = cv_cpu, sparsity = spJ, batch = true)
        @test err_func(Array(J_view), J_dense_ref) < 1e-6

        xs_big = CUDA.zeros(Float64, 2 * N)
        copyto!(@view(xs_big[1:2:(2 * N)]), xs_cu)
        xs_strided = @view xs_big[1:2:(2 * N)]
        J_strided = CUDA.zeros(Float64, N, N)
        FiniteDiff.finite_difference_jacobian!(
            J_strided, gpu_stencil_iip!, xs_strided, Val(:forward);
            colorvec = cv_cpu, sparsity = spJ, batch = true)
        @test err_func(Array(J_strided), J_dense_ref) < 1e-6

        X_big = CUDA.zeros(Float64, 4, 6)
        FX_big = CUDA.zeros(Float64, 4, 6)
        cache_nc = FiniteDiff.BatchJacobianCache(
            @view(X_big[1:2, 1:4]), @view(FX_big[1:2, 1:4]), similar(x_cu, 2), Val(:central))
        J_nc = CUDA.zeros(Float64, 2, 2)
        FiniteDiff.finite_difference_jacobian!(J_nc, gpu_dense_iip!, x_cu, cache_nc)
        @test err_func(Array(J_nc), J_ref) < 1e-8

        # Forward cache built with (x, f_in) reused with f_in (OOP, IIP device J, IIP host J)
        cache_fin_reuse_oop = FiniteDiff.BatchJacobianCache(x_cu, f_in_cu, Val(:forward); inplace = Val(false))
        @test err_func(Array(FiniteDiff.finite_difference_jacobian(gpu_dense_oop, x_cu, cache_fin_reuse_oop, f_in_cu)), J_ref) < 1e-6
        cache_fin_reuse_iip = FiniteDiff.BatchJacobianCache(x_cu, f_in_cu, Val(:forward))
        J_dev_r = CUDA.zeros(Float64, 2, 2)
        FiniteDiff.finite_difference_jacobian!(J_dev_r, gpu_dense_iip!, x_cu, cache_fin_reuse_iip, f_in_cu)
        @test err_func(Array(J_dev_r), J_ref) < 1e-6
        J_host_r = zeros(Float64, 2, 2)
        FiniteDiff.finite_difference_jacobian!(J_host_r, gpu_dense_iip!, x_cu, cache_fin_reuse_iip, f_in_cu)
        @test err_func(J_host_r, J_ref) < 1e-6

        # Wrongly shaped host J throws DimensionMismatch
        @test_throws DimensionMismatch FiniteDiff.finite_difference_jacobian!(
            zeros(Float64, 2, 4), gpu_dense_iip!, x_cu, Val(:forward); batch = true)
    end

    @testset "CuSparseMatrixCSC batched Jacobians" begin
        N = 12
        xs_cpu = collect(range(0.5, 2.0; length = N))
        xs_cu = CuArray(xs_cpu)
        f_in_st_cu = gpu_stencil_oop(reshape(xs_cu, N, 1))[:, 1]
        J_dense_ref = Matrix(Tridiagonal(fill(1.0, N - 1), fill(-2.0, N), fill(1.0, N - 1)))
        spJ = sparse(J_dense_ref)
        spJ_cusp = CUDA.CUSPARSE.CuSparseMatrixCSC(spJ)
        cv_cpu = repeat(1:3, N ÷ 3)
        cv_cu = CuArray(cv_cpu)

        for (cv_label, cv) in (("cpu colorvec", cv_cpu), ("gpu colorvec", cv_cu))
            @testset "$cv_label" begin
                for (fdtype, tol) in methods
                    # OOP -> CuSparseMatrixCSC
                    fcalls[] = 0
                    Jo = FiniteDiff.finite_difference_jacobian(
                        count_oop(gpu_stencil_oop), xs_cu, fdtype;
                        colorvec = cv, sparsity = spJ_cusp, jac_prototype = spJ_cusp, batch = true)
                    @test fcalls[] == 1 && Jo isa CUDA.CUSPARSE.CuSparseMatrixCSC &&
                        err_func(Array(SparseArrays.nonzeros(Jo)), spJ.nzval) < tol

                    # IIP cache-less without explicit sparsity (inferred from CuSparseMatrixCSC)
                    Ji = CUDA.CUSPARSE.CuSparseMatrixCSC(spJ)
                    fill!(SparseArrays.nonzeros(Ji), 0.0)
                    fcalls[] = 0
                    FiniteDiff.finite_difference_jacobian!(
                        Ji, count_iip(gpu_stencil_iip!), xs_cu, fdtype;
                        colorvec = cv, batch = true)
                    @test fcalls[] == 1 && err_func(Array(SparseArrays.nonzeros(Ji)), spJ.nzval) < tol

                    # IIP cached with NaN poisoning
                    cache_cu = FiniteDiff.BatchJacobianCache(xs_cu, xs_cu, fdtype;
                        colorvec = cv, sparsity = spJ_cusp)
                    fill!(cache_cu.X, NaN)
                    fill!(cache_cu.FX, NaN)
                    cache_cu.epsilons !== nothing && fill!(cache_cu.epsilons, NaN)
                    fill!(SparseArrays.nonzeros(Ji), NaN)
                    fcalls[] = 0
                    FiniteDiff.finite_difference_jacobian!(
                        Ji, count_iip(gpu_stencil_iip!), xs_cu, cache_cu)
                    @test fcalls[] == 1 && err_func(Array(SparseArrays.nonzeros(Ji)), spJ.nzval) < tol
                end

                # Forward with precomputed f_in
                cache_cu_fin = FiniteDiff.BatchJacobianCache(
                    similar(xs_cu, N, 3), similar(xs_cu, N, 3), similar(xs_cu, 3), Val(:forward);
                    colorvec = cv, sparsity = spJ_cusp)
                Ji_fin = CUDA.CUSPARSE.CuSparseMatrixCSC(spJ)
                fill!(SparseArrays.nonzeros(Ji_fin), 0.0)
                fcalls[] = 0
                FiniteDiff.finite_difference_jacobian!(
                    Ji_fin, count_iip(gpu_stencil_iip!), xs_cu, cache_cu_fin, f_in_st_cu)
                @test fcalls[] == 1 && err_func(Array(SparseArrays.nonzeros(Ji_fin)), spJ.nzval) < 1e-6
            end
        end

        # Block-diagonal BatchSolve-style sparsity into CuSparseMatrixCSC
        nx, nlanes = 8, 16
        I_bd = Vector{Int}(undef, nx * nx * nlanes)
        J_bd = Vector{Int}(undef, nx * nx * nlanes)
        k = 1
        for lane in 1:nlanes
            off = (lane - 1) * nx
            for c in 1:nx, r in 1:nx
                I_bd[k] = off + r
                J_bd[k] = off + c
                k += 1
            end
        end
        sp_bd = sparse(I_bd, J_bd, ones(Float64, length(I_bd)), nx * nlanes, nx * nlanes)
        J_bd_cusp = CUDA.CUSPARSE.CuSparseMatrixCSC(sp_bd)
        x_bd_cpu = collect(range(-1.0, 1.5; length = nx * nlanes))
        x_bd_cu = CuArray(x_bd_cpu)
        cv_bd_cu = CuArray(repeat(1:nx, nlanes))
        function bd_nl_iip!(FX, X)
            Xm = reshape(X, nx, nlanes, size(X, 2))
            Ym = reshape(FX, nx, nlanes, size(FX, 2))
            @. Ym = Xm^2 + 0.5 * sin(Xm)
            y_lo = @view Ym[1:(nx - 1), :, :]
            x_hi = @view Xm[2:nx, :, :]
            y_hi = @view Ym[2:nx, :, :]
            x_lo = @view Xm[1:(nx - 1), :, :]
            @. y_lo += 0.3 * x_hi
            @. y_hi -= 0.2 * x_lo * x_hi
            nothing
        end
        x_bd_mat = reshape(x_bd_cpu, nx, nlanes)
        J_bd_ref = similar(sp_bd)
        fill!(J_bd_ref.nzval, 0.0)
        for lane in 1:nlanes, c in 1:nx, r in 1:nx
            val = 0.0
            if r == c
                val += 2.0 * x_bd_mat[r, lane] + 0.5 * cos(x_bd_mat[r, lane])
                r > 1 && (val -= 0.2 * x_bd_mat[r - 1, lane])
            end
            c == r + 1 && (val += 0.3)
            c == r - 1 && (val -= 0.2 * x_bd_mat[r, lane])
            J_bd_ref[(lane - 1) * nx + r, (lane - 1) * nx + c] = val
        end
        cache_bd = FiniteDiff.BatchJacobianCache(x_bd_cu, x_bd_cu, Val(:central);
            colorvec = cv_bd_cu, sparsity = J_bd_cusp)
        FiniteDiff.finite_difference_jacobian!(J_bd_cusp, bd_nl_iip!, x_bd_cu, cache_bd)
        @test err_func(Array(SparseArrays.nonzeros(J_bd_cusp)), J_bd_ref.nzval) < 1e-8
    end

    @testset "Cache reuse across coloring and sparsity changes" begin
        x_sw_cpu = [1.0, 2.0, 3.0]
        x_sw = CuArray(x_sw_cpu)
        x_sw_orig = copy(x_sw_cpu)
        J_sw_ref = Matrix(Diagonal(2 .* x_sw_cpu))
        sp_diag = sparse(1:3, 1:3, ones(3), 3, 3)
        sq_iip!(FX, X) = (@. FX = X^2; nothing)

        for (fdtype, tol) in methods
            cache_sw = FiniteDiff.BatchJacobianCache(x_sw, x_sw, fdtype)
            # Device storage
            J_dev = CUDA.zeros(Float64, 3, 3)
            for (cv, sp) in ((1:3, nothing), (fill(1, 3), sp_diag), (CuArray(fill(1, 3)), sp_diag), (1:3, nothing))
                fill!(J_dev, 0.0)
                FiniteDiff.finite_difference_jacobian!(
                    J_dev, sq_iip!, x_sw, cache_sw; colorvec = cv, sparsity = sp)
                @test err_func(Array(J_dev), J_sw_ref) < tol
                @test Array(x_sw) == x_sw_orig
            end

            # Host storage (dense and sparse)
            J_host = zeros(Float64, 3, 3)
            J_sp = similar(sp_diag)
            for (cv, sp, target) in (
                (1:3, nothing, J_host),
                (fill(1, 3), sp_diag, J_sp),
                (CuArray(fill(1, 3)), sp_diag, J_sp),
                (1:3, nothing, J_host),
            )
                target isa SparseMatrixCSC ? fill!(target.nzval, 0.0) : fill!(target, 0.0)
                FiniteDiff.finite_difference_jacobian!(
                    target, sq_iip!, x_sw, cache_sw; colorvec = cv, sparsity = sp)
                @test err_func(Matrix(target), J_sw_ref) < tol
                @test Array(x_sw) == x_sw_orig
            end
        end
    end
end
