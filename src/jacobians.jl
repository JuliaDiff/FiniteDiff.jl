mutable struct JacobianCache{CacheType1, CacheType2, CacheType3, CacheType4,
    ColorType, SparsityType, fdtype, returntype}
    x1::CacheType1
    x2::CacheType2
    fx::CacheType3
    fx1::CacheType4
    colorvec::ColorType
    sparsity::SparsityType
end

function JacobianCache(
        x,
        fdtype::Union{Val{T1}, Type{T1}} = Val(:forward),
        returntype::Type{T2} = eltype(x);
        inplace::Union{Val{T3}, Type{T3}} = Val(true),
        colorvec = 1:length(x),
        sparsity = nothing) where {T1, T2, T3}
    fdtype isa Type && (fdtype = fdtype())
    inplace isa Type && (inplace = inplace())
    if eltype(x) <: Real && fdtype==Val(:complex)
        x1 = false .* im .* x
        _fx = false .* im .* x
    else
        x1 = copy(x)
        _fx = copy(x)
    end

    if fdtype==Val(:complex)
        _fx1 = nothing
    else
        _fx1 = copy(x)
    end

    JacobianCache(
        x1, _fx, _fx1, fdtype, returntype; colorvec = colorvec, sparsity = sparsity)
end

"""
    FiniteDiff.JacobianCache(
        x,
        fdtype     :: Type{T1} = Val{:central},
        returntype :: Type{T2} = eltype(x),
        colorvec = 1:length(x)
        sparsity = nothing)

Allocating Cache Constructor.

This assumes the Jacobian is square.
"""
function JacobianCache(
        x,
        fx,
        fdtype::Union{Val{T1}, Type{T1}} = Val(:forward),
        returntype::Type{T2} = eltype(x);
        inplace::Union{Val{T3}, Type{T3}} = Val(true),
        colorvec = 1:length(x),
        sparsity = nothing) where {T1, T2, T3}
    fdtype isa Type && (fdtype = fdtype())
    inplace isa Type && (inplace = inplace())
    if eltype(x) <: Real && fdtype==Val(:complex)
        x1 = false .* im .* x
    else
        x1 = copy(x)
    end

    if eltype(fx) <: Real && fdtype==Val(:complex)
        _fx = false .* im .* fx
    else
        _fx = copy(fx)
    end

    if fdtype==Val(:complex)
        _fx1 = nothing
    else
        _fx1 = copy(fx)
    end

    JacobianCache(
        x1, _fx, _fx1, fdtype, returntype; colorvec = colorvec, sparsity = sparsity)
end

"""
    FiniteDiff.JacobianCache(
        x1,
        fx,
        fx1,
        fdtype     :: Type{T1} = Val{:central},
        returntype :: Type{T2} = eltype(fx);
        colorvec = 1:length(x1),
        sparsity = nothing)

Non-Allocating Cache Constructor.
"""
function JacobianCache(
        x1,
        fx,
        fx1,
        fdtype::Union{Val{T1}, Type{T1}} = Val(:forward),
        returntype::Type{T2} = eltype(fx);
        inplace::Union{Val{T3}, Type{T3}} = Val(true),
        colorvec = 1:length(x1),
        sparsity = nothing) where {T1, T2, T3}
    fdtype isa Type && (fdtype = fdtype())
    inplace isa Type && (inplace = inplace())
    if fdtype==Val(:complex)
        !(returntype<:Real) && fdtype_error(returntype)

        if eltype(fx) <: Real
            _fx = false .* im .* fx
        else
            _fx = fx
        end
        if eltype(x1) <: Real
            _x1 = false .* im .* x1
        else
            _x1 = x1
        end
    else
        _x1 = x1
        @assert eltype(fx) == T2
        @assert eltype(fx1) == T2
        _fx = fx
    end
    _x2 = zero(_x1)
    JacobianCache{typeof(_x1), typeof(_x2), typeof(_fx), typeof(fx1),
        typeof(colorvec), typeof(sparsity), fdtype, returntype}(
        _x1, _x2, _fx, fx1, colorvec, sparsity)
end

"""
    _make_Ji(::AbstractArray, rows_index, cols_index, dx, colorvec, color_i, nrows, ncols)

Internal function to construct the Jacobian contribution matrix for sparse Jacobian computation.

Creates a matrix `Ji` that represents the contribution of the `color_i` color group 
to the Jacobian. This is used in graph-coloring based sparse Jacobian computation.

# Arguments
- `::AbstractArray`: Array type dispatch
- `rows_index`: Row indices of non-zero elements
- `cols_index`: Column indices of non-zero elements  
- `dx`: Computed finite difference values
- `colorvec`: Vector assigning colors to columns
- `color_i`: Current color being processed
- `nrows`: Number of rows in the Jacobian
- `ncols`: Number of columns in the Jacobian

# Returns
- `Ji`: Matrix containing the Jacobian entries for the current color
"""
function _make_Ji(
        ::AbstractArray, rows_index, cols_index, dx, colorvec, color_i, nrows, ncols)
    pick_inds = [i for i in 1:length(rows_index) if colorvec[cols_index[i]] == color_i]
    rows_index_c = rows_index[pick_inds]
    cols_index_c = cols_index[pick_inds]
    len_rows = length(pick_inds)
    unused_rows = setdiff(1:nrows, rows_index_c)
    perm_rows = sortperm(vcat(rows_index_c, unused_rows))
    cols_index_c = vcat(cols_index_c, zeros(Int, nrows-len_rows))[perm_rows]
    Ji = [j==cols_index_c[i] ? dx[i] : false for i in 1:nrows, j in 1:ncols]
    Ji
end

"""
    _make_Ji(::AbstractArray, xtype, dx, color_i, nrows, ncols)

Internal function to construct the Jacobian contribution matrix for dense Jacobian computation.

Creates a matrix `Ji` by placing the finite difference vector `dx` in the column 
corresponding to `color_i`, with zeros elsewhere. This is used for dense Jacobian
computation without sparsity structure.

# Arguments
- `::AbstractArray`: Array type dispatch
- `xtype`: Type of the input vector (for type stability)
- `dx`: Computed finite difference values
- `color_i`: Current color/column being processed
- `nrows`: Number of rows in the Jacobian
- `ncols`: Number of columns in the Jacobian

# Returns
- `Ji`: Matrix containing the Jacobian entries for the current column
"""
function _make_Ji(::AbstractArray, xtype, dx, color_i, nrows, ncols)
    Ji = mapreduce(i -> i==color_i ? dx : zero(dx), hcat, 1:ncols)
    size(Ji) != (nrows, ncols) ? reshape(Ji, (nrows, ncols)) : Ji #branch when size(dx) == (1,) => size(Ji) == (1,) while size(J) == (1,1)
end

"""
    BatchJacobianCache{XType, FXType, EpsType, ColorType, SparsityType, DecompType, fdtype, returntype}

Preallocated cache for batched finite difference Jacobian evaluation.
"""
struct BatchJacobianCache{XType, FXType, EpsType, ColorType, SparsityType,
    DecompType, fdtype, returntype}
    X::XType
    FX::FXType
    epsilons::EpsType
    colorvec::ColorType
    sparsity::SparsityType
    decomp::DecompType
end

_batch_ncols(::Val{:forward}, ncolors::Int, has_f_in::Bool = false) =
    has_f_in ? ncolors : ncolors + 1
_batch_ncols(::Val{:central}, ncolors::Int, has_f_in::Bool = false) = 2 * ncolors
_batch_ncols(::Val{:complex}, ncolors::Int, has_f_in::Bool = false) = ncolors

_is_sparse_matrix(::Any) = false
_batch_dev_template(x) = x
_batch_device(x) = ArrayInterface.device(x)

function _make_batch_decomp(X, colorvec, sparsity)
    _fast_scalar_indexing(X) && return nothing
    cv_dev = _to_device(_batch_dev_template(X), _vec(colorvec))
    if sparsity === nothing
        return _is_identity_coloring(colorvec, size(X, 1)) ? nothing :
            (cv_dev = cv_dev, rows_dev = nothing, cols_dev = nothing)
    end
    rows_index, cols_index = _batch_sparsity_indices(sparsity)
    tmpl = _batch_dev_template(X)
    (cv_dev = cv_dev,
     rows_dev = _to_device(tmpl, rows_index),
     cols_dev = _to_device(tmpl, cols_index))
end

function _validate_batch_fdtype(fdtype_val, returntype)
    (fdtype_val == Val(:forward) || fdtype_val == Val(:central) ||
     (fdtype_val == Val(:complex) && returntype <: Real)) || fdtype_error(returntype)
    nothing
end

"""
    FiniteDiff.BatchJacobianCache(X, FX, epsilons, fdtype = Val(:forward), returntype = ...;
        colorvec = 1:size(X, 1), sparsity = nothing)

Non-allocating cache constructor. `FX` may be `nothing` for out-of-place calls,
and `epsilons` may be `nothing` for `Val(:complex)`.
"""
function BatchJacobianCache(
        X,
        FX,
        epsilons,
        fdtype::Union{Val{T1}, Type{T1}} = Val(:forward),
        returntype::Type{T2} = begin
            rt = FX === nothing ? eltype(X) : eltype(FX)
            (fdtype === Val(:complex) || fdtype === Val{:complex}) ? real(rt) : rt
        end;
        colorvec = 1:size(X, 1),
        sparsity = nothing) where {T1, T2}
    fdtype_val = fdtype isa Type ? fdtype() : fdtype
    _validate_batch_fdtype(fdtype_val, returntype)
    epsilons === nothing && fdtype_val != Val(:complex) && throw(ArgumentError(
        "BatchJacobianCache requires an `epsilons` vector for `fdtype = $(fdtype_val)`"))
    decomp = _make_batch_decomp(X, colorvec, sparsity)
    BatchJacobianCache{typeof(X), typeof(FX), typeof(epsilons), typeof(colorvec),
        typeof(sparsity), typeof(decomp), fdtype_val, returntype}(
        X, FX, epsilons, colorvec, sparsity, decomp)
end

function _make_batch_cache(x, m::Int, fdtype, returntype;
        fx_template = x,
        inplace::Union{Val, Type} = Val(true),
        colorvec = 1:length(x),
        sparsity = nothing,
        has_f_in::Bool = false)
    fdtype_val = fdtype isa Type ? fdtype() : fdtype
    inplace_val = inplace isa Type ? inplace() : inplace
    _validate_batch_fdtype(fdtype_val, returntype)
    ncolors = maximum(colorvec)
    ncols = _batch_ncols(fdtype_val, ncolors, has_f_in)
    x_eltype = fdtype_val == Val(:complex) && eltype(x) <: Real ?
        complex(eltype(x)) : eltype(x)
    X = similar(x, x_eltype, length(x), ncols)
    FX = inplace_val == Val(true) ?
        similar(fx_template,
            fdtype_val == Val(:complex) && returntype <: Real ? complex(returntype) : returntype,
            m, ncols) : nothing
    epsilons = fdtype_val == Val(:complex) ?
        nothing : similar(x, float(real(eltype(x))), ncolors)
    decomp = _make_batch_decomp(X, colorvec, sparsity)
    BatchJacobianCache{typeof(X), typeof(FX), typeof(epsilons), typeof(colorvec),
        typeof(sparsity), typeof(decomp), fdtype_val, returntype}(
        X, FX, epsilons, colorvec, sparsity, decomp)
end

"""
    FiniteDiff.BatchJacobianCache(x, fx, fdtype = Val(:forward), returntype = eltype(fx);
        inplace = Val(true), colorvec = 1:length(x), sparsity = nothing)

Allocating cache constructor supporting non-square Jacobians with output prototype `fx`.
"""
function BatchJacobianCache(
        x,
        fx,
        fdtype::Union{Val{T1}, Type{T1}} = Val(:forward),
        returntype::Type{T2} = eltype(fx);
        inplace::Union{Val{T3}, Type{T3}} = Val(true),
        colorvec = 1:length(x),
        sparsity = nothing) where {T1, T2, T3}
    _make_batch_cache(x, length(fx), fdtype, returntype;
        fx_template = fx, inplace = inplace, colorvec = colorvec, sparsity = sparsity)
end

"""
    FiniteDiff.BatchJacobianCache(x, fdtype = Val(:forward), returntype = eltype(x);
        inplace = Val(true), colorvec = 1:length(x), sparsity = nothing)

Allocating cache constructor assuming a square Jacobian.
"""
function BatchJacobianCache(
        x,
        fdtype::Union{Val{T1}, Type{T1}} = Val(:forward),
        returntype::Type{T2} = eltype(x);
        inplace::Union{Val{T3}, Type{T3}} = Val(true),
        colorvec = 1:length(x),
        sparsity = nothing) where {T1, T2, T3}
    BatchJacobianCache(x, x, fdtype, returntype;
        inplace = inplace, colorvec = colorvec, sparsity = sparsity)
end

_is_identity_coloring(colorvec::AbstractUnitRange, n::Int) =
    first(colorvec) == 1 && last(colorvec) == n
_is_identity_coloring(colorvec, n::Int) = false

function _fast_scalar_indexing(x::AbstractArray)
    ArrayInterface.fast_scalar_indexing(x) || return false
    p = parent(x)
    p === x ? true : _fast_scalar_indexing(p)
end
_fast_scalar_indexing(x) = ArrayInterface.fast_scalar_indexing(x)

function _batch_eps_view(epsilons, ncolors::Int)
    epsilons === nothing && return nothing
    length(epsilons) >= ncolors || throw(DimensionMismatch(
        "BatchJacobianCache.epsilons has length $(length(epsilons)), expected at least $ncolors"))
    length(epsilons) == ncolors ? epsilons : @view(epsilons[1:ncolors])
end

function _to_device(template, v)
    if !_fast_scalar_indexing(template) && _fast_scalar_indexing(v)
        src = v isa Array ? v : collect(v)
        return copyto!(similar(template, eltype(src), size(src)), src)
    end
    v
end

function _batch_sparsity_indices(sparsity)
    if ArrayInterface.has_sparsestruct(sparsity)
        return ArrayInterface.findstructralnz(sparsity)
    end
    sp_host = (sparsity isa DenseMatrix && _fast_scalar_indexing(sparsity)) ?
        sparsity : Array(sparsity)
    _findstructralnz(sp_host)
end

function _add_batch_diag!(X, v, col_offset::Int, sign::Int = 1)
    if _fast_scalar_indexing(X)
        @inbounds for i in axes(X, 1)
            X[i, i + col_offset] += sign * (v isa AbstractVector ? v[i] : v)
        end
    else
        view(X, diagind(X, col_offset)) .+= sign .* v
    end
    nothing
end

@inline _safe_sqrt4(s) = iszero(s) ? zero(s) : sqrt(sqrt(s))

@inline function _batch_scatter_val(dF, r, c, cv)
    col = cv[c]
    col > 0 ? dF[r, col] : zero(eltype(dF))
end

function _batch_decompress_cpu!(J, sparsity, rows_index, cols_index,
        dF, cv, sparseCSC_common_sparsity::Bool, inv_eps)
    fill_matrix!(J, false)
    if inv_eps === nothing
        @inbounds for i in 1:length(cols_index)
            c = cv[cols_index[i]]
            if c > 0
                r = rows_index[i]
                J[r, cols_index[i]] = dF[r, c]
            end
        end
    else
        @inbounds for i in 1:length(cols_index)
            c = cv[cols_index[i]]
            if c > 0
                r = rows_index[i]
                J[r, cols_index[i]] = imag(dF[r, c]) * inv_eps
            end
        end
    end
    nothing
end

function _batch_decompress_gpu!(J, sparsity, dF, rows_dev, cols_dev, cv_dev)
    fill_matrix!(J, false)
    @. void_setindex!((J,), _batch_scatter_val((dF,), rows_dev, cols_dev, (cv_dev,)),
        rows_dev, cols_dev)
    nothing
end

function _fill_batch_inputs!(X, epsilons, x, fdtype, has_f_in::Bool,
        colorvec, sparsity, relstep, absstep, dir, ncolors::Int = maximum(colorvec),
        cached_cv = nothing)
    vecx = _vec(x)
    n = length(vecx)

    if sparsity === nothing && _is_identity_coloring(colorvec, n)
        X .= vecx
        if fdtype == Val(:forward)
            epsilons .= max.(relstep .* abs.(vecx), absstep) .* dir
            _add_batch_diag!(X, epsilons, has_f_in ? 0 : 1)
        elseif fdtype == Val(:central)
            epsilons .= max.(relstep .* abs.(vecx), absstep)
            _add_batch_diag!(X, epsilons, 0)
            _add_batch_diag!(X, epsilons, n, -1)
        else # Val(:complex)
            _add_batch_diag!(X, im * eps(real(eltype(x))), 0)
        end
        return nothing
    end

    vec_cv = _vec(colorvec)
    if _fast_scalar_indexing(X) && _fast_scalar_indexing(vecx) && _fast_scalar_indexing(vec_cv)
        if fdtype == Val(:complex)
            X .= vecx
            step = im * eps(real(eltype(x)))
            @inbounds for i in 1:n
                c = vec_cv[i]
                if c > 0
                    X[i, c] += step
                end
            end
            return nothing
        end

        is_fwd = fdtype == Val(:forward)
        col_offset = (is_fwd && !has_f_in) ? 1 : 0
        fill!(epsilons, zero(eltype(epsilons)))
        @inbounds for i in 1:n
            c = vec_cv[i]
            if c > 0
                epsilons[c] += abs2(vecx[i])
            end
        end
        @inbounds for c in 1:ncolors
            s = epsilons[c]
            r = _safe_sqrt4(s)
            epsilons[c] = compute_epsilon(fdtype, r, relstep, absstep, dir)
        end
        X .= vecx
        @inbounds for i in 1:n
            c = vec_cv[i]
            if c > 0
                ec = epsilons[c]
                X[i, c + col_offset] += ec
                if !is_fwd
                    X[i, ncolors + c] -= ec
                end
            end
        end
        return nothing
    end

    dev_colorvec = cached_cv !== nothing ? cached_cv : _to_device(_batch_dev_template(vecx), vec_cv)
    if fdtype == Val(:complex)
        if ncolors > 0
            step = im * eps(real(eltype(x)))
            colors_row = transpose(1:ncolors)
            X .= vecx .+ ifelse.(dev_colorvec .== colors_row, step, zero(step))
        end
        return nothing
    end

    is_fwd = fdtype == Val(:forward)
    col_offset = (is_fwd && !has_f_in) ? 1 : 0
    col_offset == 1 && (view(X, :, 1) .= vecx)
    ncolors == 0 && return nothing

    colors_row = transpose(1:ncolors)
    X_fwd = @view(X[:, (1 + col_offset):(ncolors + col_offset)])
    Treal = eltype(epsilons)
    X_fwd .= ifelse.(dev_colorvec .== colors_row, abs2.(vecx), zero(Treal))
    if eltype(X_fwd) <: Real
        sum!(reshape(epsilons, 1, ncolors), X_fwd)
    else
        epsilons .= vec(sum(real, X_fwd; dims = 1))
    end
    if is_fwd
        epsilons .= max.(relstep .* _safe_sqrt4.(epsilons), absstep) .* dir
    else
        epsilons .= max.(relstep .* _safe_sqrt4.(epsilons), absstep)
    end
    eps_row = transpose(epsilons)
    X_fwd .= vecx .+ ifelse.(dev_colorvec .== colors_row, eps_row, zero(Treal))
    if !is_fwd
        X_bwd = @view(X[:, (ncolors + 1):(2 * ncolors)])
        X_bwd .= vecx .- ifelse.(dev_colorvec .== colors_row, eps_row, zero(Treal))
    end
    nothing
end

function _batch_diff!(dest, FX, eps_used, fdtype, f_in, ncolors, x)
    if fdtype == Val(:forward)
        eps_row = transpose(eps_used)
        if f_in isa Nothing
            dest .= (@view(FX[:, 2:(ncolors + 1)]) .- @view(FX[:, 1])) ./ eps_row
        else
            dest .= (FX .- _vec(f_in)) ./ eps_row
        end
    elseif fdtype == Val(:central)
        dest .= (@view(FX[:, 1:ncolors]) .-
            @view(FX[:, (ncolors + 1):(2 * ncolors)])) ./ (2 .* transpose(eps_used))
    else # Val(:complex)
        dest .= imag.(FX) ./ eps(real(eltype(x)))
    end
    dest
end

function _batch_jacobian_oop(f::F, x, X_used, eps_used, fdtype, f_in,
        colorvec, sparsity, jac_prototype, relstep, absstep, dir,
        ncolors::Int = maximum(colorvec), decomp = nothing) where {F}
    has_f_in = fdtype == Val(:forward) && !(f_in isa Nothing)
    cached_cv = decomp === nothing ? nothing : decomp.cv_dev
    _fill_batch_inputs!(X_used, eps_used, x, fdtype, has_f_in,
        colorvec, sparsity, relstep, absstep, dir, ncolors, cached_cv)
    FX = f(X_used)

    dF = if fdtype == Val(:forward)
        eps_row = transpose(eps_used)
        has_f_in ? (FX .- _vec(f_in)) ./ eps_row :
            (@view(FX[:, 2:(ncolors + 1)]) .- @view(FX[:, 1])) ./ eps_row
    elseif fdtype == Val(:central)
        (@view(FX[:, 1:ncolors]) .- @view(FX[:, (ncolors + 1):(2 * ncolors)])) ./
            (2 .* transpose(eps_used))
    else # Val(:complex)
        imag.(FX) ./ eps(real(eltype(x)))
    end

    if jac_prototype isa Nothing && sparsity isa Nothing
        return dF
    end

    J = if jac_prototype isa Nothing
        zeros(eltype(dF), size(sparsity))
    elseif _is_sparse_matrix(jac_prototype) && !_fast_scalar_indexing(jac_prototype)
        Jt = similar(jac_prototype, eltype(dF))
        fill_matrix!(Jt, false)
        Jt
    else
        zero(jac_prototype)
    end
    fast_idx = _fast_scalar_indexing(J)
    if !fast_idx
        if sparsity isa Nothing && size(J) == size(dF)
            copyto!(J, dF)
            return J
        elseif !(sparsity isa Nothing)
            if ncolors == 0
                fill_matrix!(J, false)
                return J
            end
            tmpl = _batch_dev_template(J)
            if decomp !== nothing && decomp.rows_dev !== nothing &&
                    _batch_device(decomp.rows_dev) === _batch_device(tmpl)
                rows_dev, cols_dev, cv_dev = decomp.rows_dev, decomp.cols_dev, decomp.cv_dev
            else
                rows_index, cols_index = _batch_sparsity_indices(sparsity)
                rows_dev = _to_device(tmpl, rows_index)
                cols_dev = _to_device(tmpl, cols_index)
                cv_dev = _to_device(tmpl, _vec(colorvec))
            end
            _batch_decompress_gpu!(J, sparsity, dF, rows_dev, cols_dev, cv_dev)
            return J
        end
    end
    dF_use = fast_idx && !_fast_scalar_indexing(dF) ? Array(dF) : dF
    cv_use = fast_idx && !_fast_scalar_indexing(colorvec) ? Array(colorvec) : colorvec
    nrows, ncols = size(J)
    if sparsity isa Nothing
        @inbounds for color_i in 1:ncolors
            J = J + _make_Ji(J, eltype(x), @view(dF_use[:, color_i]), color_i, nrows, ncols)
        end
    else
        rows_index, cols_index = _batch_sparsity_indices(sparsity)
        @inbounds for color_i in 1:ncolors
            J = J + _make_Ji(J, rows_index, cols_index, @view(dF_use[:, color_i]),
                cv_use, color_i, nrows, ncols)
        end
    end
    J
end

function _batch_jacobian_iip!(J, f::F, x, X_used, FX_used, eps_used, fdtype, f_in,
        colorvec, sparsity, relstep, absstep, dir,
        ncolors::Int = maximum(colorvec), decomp = nothing) where {F}
    has_f_in = fdtype == Val(:forward) && !(f_in isa Nothing)
    cached_cv = decomp === nothing ? nothing : decomp.cv_dev
    _fill_batch_inputs!(X_used, eps_used, x, fdtype, has_f_in,
        colorvec, sparsity, relstep, absstep, dir, ncolors, cached_cv)
    f(FX_used, X_used)

    fast_idx = _fast_scalar_indexing(J)
    if sparsity isa Nothing
        if fast_idx && !_fast_scalar_indexing(FX_used)
            dF = if fdtype == Val(:forward)
                dest = has_f_in ? FX_used : @view(FX_used[:, 2:(ncolors + 1)])
                _batch_diff!(dest, FX_used, eps_used, fdtype, f_in, ncolors, x)
            elseif fdtype == Val(:central)
                _batch_diff!(@view(FX_used[:, 1:ncolors]), FX_used, eps_used, fdtype, f_in, ncolors, x)
            else # Val(:complex)
                imag.(FX_used) ./ eps(real(eltype(x)))
            end
            size(J) == size(dF) || throw(DimensionMismatch(
                "Jacobian destination J has size $(size(J)), expected $(size(dF))"))
            copyto!(J, J isa Array ? dF : Array(dF))
        else
            _batch_diff!(J, FX_used, eps_used, fdtype, f_in, ncolors, x)
        end
        return nothing
    end

    if ncolors == 0
        fill_matrix!(J, false)
        return nothing
    end

    if fast_idx
        rows_index, cols_index = if _use_findstructralnz(sparsity)
            ArrayInterface.findstructralnz(sparsity)
        elseif ArrayInterface.has_sparsestruct(sparsity)
            nothing, nothing
        else
            _batch_sparsity_indices(sparsity)
        end
        sparseCSC_common_sparsity = _use_sparseCSC_common_sparsity(J, sparsity)
        dF, inv_eps = if fdtype == Val(:forward)
            dest = has_f_in ? FX_used : @view(FX_used[:, 2:(ncolors + 1)])
            _batch_diff!(dest, FX_used, eps_used, fdtype, f_in, ncolors, x), nothing
        elseif fdtype == Val(:central)
            _batch_diff!(@view(FX_used[:, 1:ncolors]), FX_used, eps_used, fdtype, f_in, ncolors, x), nothing
        else # Val(:complex)
            FX_used, inv(eps(real(eltype(x))))
        end
        dF_use = !_fast_scalar_indexing(dF) ? Array(dF) : dF
        cv_use = !_fast_scalar_indexing(colorvec) ? Array(colorvec) : colorvec
        _batch_decompress_cpu!(J, sparsity, rows_index, cols_index,
            dF_use, _vec(cv_use), sparseCSC_common_sparsity, inv_eps)
    else
        dF = if fdtype == Val(:forward)
            dest = has_f_in ? FX_used : @view(FX_used[:, 2:(ncolors + 1)])
            _batch_diff!(dest, FX_used, eps_used, fdtype, f_in, ncolors, x)
        elseif fdtype == Val(:central)
            _batch_diff!(@view(FX_used[:, 1:ncolors]), FX_used, eps_used, fdtype, f_in, ncolors, x)
        else # Val(:complex)
            imag.(FX_used) ./ eps(real(eltype(x)))
        end
        tmpl = _batch_dev_template(J)
        if decomp !== nothing && decomp.rows_dev !== nothing &&
                _batch_device(decomp.rows_dev) === _batch_device(tmpl)
            rows_dev, cols_dev, cv_dev = decomp.rows_dev, decomp.cols_dev, decomp.cv_dev
        else
            rows_index, cols_index = _batch_sparsity_indices(sparsity)
            rows_dev = _to_device(tmpl, rows_index)
            cols_dev = _to_device(tmpl, cols_index)
            cv_dev = _to_device(tmpl, _vec(colorvec))
        end
        _batch_decompress_gpu!(J, sparsity, dF, rows_dev, cols_dev, cv_dev)
    end
    nothing
end

"""
    FiniteDiff.finite_difference_jacobian(f, x, cache::BatchJacobianCache, f_in = nothing;
        relstep, absstep, colorvec, sparsity, jac_prototype, dir)

Compute the Jacobian of a column-batched out-of-place function `f(X)` in a
single call using a preallocated [`BatchJacobianCache`](@ref).
"""
function finite_difference_jacobian(
        f::F,
        x,
        cache::BatchJacobianCache{XType, FXType, EpsType, cType, sType, dType, fdtype, returntype},
        f_in = nothing;
        relstep = default_relstep(fdtype, eltype(x)),
        absstep = relstep,
        colorvec = cache.colorvec,
        sparsity = cache.sparsity,
        jac_prototype = nothing,
        dir = true) where {F, XType, FXType, EpsType, cType, sType, dType, fdtype, returntype}
    ncolors = maximum(colorvec)
    has_f_in = fdtype == Val(:forward) && !(f_in isa Nothing)
    ncols_needed = _batch_ncols(fdtype, ncolors, has_f_in)
    eps_used = fdtype == Val(:complex) ? nothing : _batch_eps_view(cache.epsilons, ncolors)
    decomp = (colorvec === cache.colorvec && sparsity === cache.sparsity) ? cache.decomp : nothing
    if size(cache.X, 2) == ncols_needed
        return _batch_jacobian_oop(f, x, cache.X, eps_used, fdtype,
            f_in, colorvec, sparsity, jac_prototype, relstep, absstep, dir, ncolors, decomp)
    elseif size(cache.X, 2) > ncols_needed
        return _batch_jacobian_oop(f, x, @view(cache.X[:, 1:ncols_needed]), eps_used,
            fdtype, f_in, colorvec, sparsity, jac_prototype, relstep, absstep, dir, ncolors, decomp)
    else
        throw(DimensionMismatch(
            "BatchJacobianCache.X has $(size(cache.X, 2)) columns, expected at least $ncols_needed"))
    end
end

"""
    FiniteDiff.finite_difference_jacobian!(J, f, x, cache::BatchJacobianCache, f_in = nothing;
        relstep, absstep, colorvec, sparsity, dir)

Compute the Jacobian of a column-batched in-place function `f(FX, X)` into `J`
in a single call using a preallocated [`BatchJacobianCache`](@ref).
"""
function finite_difference_jacobian!(
        J,
        f::F,
        x,
        cache::BatchJacobianCache{XType, FXType, EpsType, cType, sType, dType, fdtype, returntype},
        f_in = nothing;
        relstep = default_relstep(fdtype, eltype(x)),
        absstep = relstep,
        colorvec = cache.colorvec,
        sparsity = cache.sparsity,
        dir = true) where {F, XType, FXType, EpsType, cType, sType, dType, fdtype, returntype}
    cache.FX === nothing && throw(ArgumentError(
        "BatchJacobianCache.FX is `nothing`; construct the cache with `inplace = Val(true)` for `finite_difference_jacobian!`"))
    ncolors = maximum(colorvec)
    has_f_in = fdtype == Val(:forward) && !(f_in isa Nothing)
    ncols_needed = _batch_ncols(fdtype, ncolors, has_f_in)
    eps_used = fdtype == Val(:complex) ? nothing : _batch_eps_view(cache.epsilons, ncolors)
    decomp = (colorvec === cache.colorvec && sparsity === cache.sparsity) ? cache.decomp : nothing
    if size(cache.X, 2) == ncols_needed && size(cache.FX, 2) == ncols_needed
        return _batch_jacobian_iip!(J, f, x, cache.X, cache.FX, eps_used,
            fdtype, f_in, colorvec, sparsity, relstep, absstep, dir, ncolors, decomp)
    elseif size(cache.X, 2) >= ncols_needed && size(cache.FX, 2) >= ncols_needed
        return _batch_jacobian_iip!(J, f, x, @view(cache.X[:, 1:ncols_needed]),
            @view(cache.FX[:, 1:ncols_needed]), eps_used, fdtype,
            f_in, colorvec, sparsity, relstep, absstep, dir, ncolors, decomp)
    else
        throw(DimensionMismatch(
            "BatchJacobianCache requires at least $ncols_needed columns; got size(X, 2) = $(size(cache.X, 2)), size(FX, 2) = $(size(cache.FX, 2))"))
    end
end

"""
    FiniteDiff.finite_difference_jacobian(
        f,
        x          :: AbstractArray{<:Number},
        fdtype     :: Type{T1} = Val{:forward},
        returntype :: Type{T2} = eltype(x),
        f_in                   = nothing;
        relstep       = default_relstep(fdtype, eltype(x)),
        absstep       = relstep,
        colorvec      = 1:length(x),
        sparsity      = nothing,
        jac_prototype = nothing,
        dir           = true,
        batch         = false)

Compute the Jacobian matrix of function `f` at point `x` using finite differences.

This is the cache-less version that allocates temporary arrays internally. 
The Jacobian `J[i,j] = ∂f[i]/∂x[j]` is computed using the specified finite 
difference method. Supports sparse Jacobians via graph coloring.

# Arguments
- `f`: Function to differentiate (vector→vector map, or column-batched matrix→matrix map when `batch=true`)
- `x::AbstractArray{<:Number}`: Point at which to evaluate the Jacobian
- `fdtype::Type{T1}=Val{:forward}`: Finite difference method (`:forward`, `:central`, `:complex`)
- `returntype::Type{T2}=eltype(x)`: Element type of the function output
- `f_in=nothing`: Pre-computed `f(x)` value (if available)

# Keyword Arguments
- `relstep`: Relative step size (default: method-dependent optimal value)
- `absstep=relstep`: Absolute step size fallback
- `colorvec=1:length(x)`: Column coloring for sparse Jacobians  
- `sparsity=nothing`: Sparsity pattern for the Jacobian
- `jac_prototype=nothing`: Prototype matrix defining Jacobian structure
- `dir=true`: Direction for step size (typically ±1)
- `batch=false`: When `true`, evaluate all perturbations in a single call `f(X)` where each column of `X` is an input point

# Returns
- Jacobian matrix `J` where `J[i,j] = ∂f[i]/∂x[j]`

# Examples
```julia
f(x) = [x[1]^2 + x[2], x[1] * x[2]]
x = [1.0, 2.0]
J = finite_difference_jacobian(f, x)  # 2×2 matrix
```

# Notes
- Forward differences: `O(n)` function evaluations, `O(h)` accuracy
- Central differences: `O(2n)` function evaluations, `O(h²)` accuracy  
- Complex step: `O(n)` function evaluations, machine precision accuracy
- Sparse Jacobians use graph coloring to reduce function evaluations
- With `batch=true`, `f` is evaluated once with `ncolors+1` columns (`:forward` without `f_in`), `ncolors` columns (`:forward` with `f_in` or `:complex`), or `2*ncolors` columns (`:central`)
"""
Base.@constprop :aggressive function finite_difference_jacobian(f, x,
        fdtype = Val(:forward),
        returntype = eltype(x),
        f_in = nothing;
        relstep = default_relstep(fdtype, eltype(x)),
        absstep = relstep,
        colorvec = 1:length(x),
        sparsity = nothing,
        jac_prototype = nothing,
        dir = true,
        batch::Bool = false)
    if batch
        fdtype_val = fdtype isa Type ? fdtype() : fdtype
        has_f_in = fdtype_val == Val(:forward) && !(f_in isa Nothing)
        cache = _make_batch_cache(x, 0, fdtype_val, returntype;
            inplace = Val(false), colorvec = colorvec, sparsity = sparsity,
            has_f_in = has_f_in)
        return finite_difference_jacobian(
            f, x, cache, f_in; relstep = relstep, absstep = absstep,
            colorvec = colorvec, sparsity = sparsity, jac_prototype = jac_prototype,
            dir = dir)
    end
    if f_in isa Nothing
        fx = f(x)
    else
        fx = f_in
    end
    cache = JacobianCache(x, fx, fdtype, returntype)
    finite_difference_jacobian(
        f, x, cache, fx; relstep = relstep, absstep = absstep, colorvec = colorvec,
        sparsity = sparsity, jac_prototype = jac_prototype, dir = dir)
end

void_setindex!(args...) = (setindex!(args...); return)

"""
    FiniteDiff.finite_difference_jacobian(
        f,
        x,
        cache::JacobianCache;
        relstep       = default_relstep(fdtype, eltype(x)),
        absstep       = relstep,
        colorvec      = cache.colorvec,
        sparsity      = cache.sparsity,
        jac_prototype = nothing,
        dir           = true)

Cached.
"""
function finite_difference_jacobian(
        f,
        x,
        cache::JacobianCache{T1, T2, T3, T4, cType, sType, fdtype, returntype},
        f_in = nothing;
        relstep = default_relstep(fdtype, eltype(x)),
        absstep = relstep,
        colorvec = cache.colorvec,
        sparsity = cache.sparsity,
        jac_prototype = nothing,
        dir = true) where {T1, T2, T3, T4, cType, sType, fdtype, returntype}
    x1, fx, fx1 = cache.x1, cache.fx, cache.fx1

    # Issue #213: cache.x1 may have been initialized via `similar(x)` (e.g. by
    # DifferentiationInterface) or built around a previous x. Synchronize it
    # with the current x so the cache is observably consistent after the call.
    if x1 isa AbstractArray && ArrayInterface.ismutable(x1) && x1 !== x
        copyto!(x1, x)
    end

    # Single assignment site: `vecfx` is captured by the `calculate_Ji_*` closures
    # below, and a captured variable with several assignment sites is boxed, which
    # makes the whole function's return type uninferrable.
    vecfx = if !(f_in isa Nothing)
        _vec(f_in)
    elseif fdtype == Val(:forward)
        _vec(f(x))
    elseif fdtype == Val(:complex) && returntype <: Real
        real(fx)
    else
        _vec(fx)
    end
    vecx = _vec(x)
    J = jac_prototype isa Nothing ?
        (sparsity isa Nothing ? Array{eltype(x), 2}(undef, length(vecfx), 0) :
         zeros(eltype(x), size(sparsity))) : zero(jac_prototype)
    nrows, ncols = size(J)

    if !(sparsity isa Nothing)
        structural_rows, structural_cols = ArrayInterface.findstructralnz(sparsity)
        rows_index = [structural_rows[i] for i in 1:length(structural_rows)]
        cols_index = [structural_cols[i] for i in 1:length(structural_cols)]
    end

    if fdtype == Val(:forward)
        # `local` keeps these from aliasing (and thereby boxing) the same-named
        # variables of the enclosing function; see the `vecfx` comment above.
        function calculate_Ji_forward(i)
            local x_save, epsilon, _vecx1, _x1, vecfx1, dx
            x_save = ArrayInterface.allowed_getindex(vecx, i)
            epsilon = compute_epsilon(Val(:forward), x_save, relstep, absstep, dir)
            _vecx1 = setindex(vecx, x_save+epsilon, i)
            _x1 = ArrayInterface.restructure(x, _vecx1)
            vecfx1 = _vec(f(_x1))
            dx = (vecfx1-vecfx) / epsilon
            return dx
        end

        if jac_prototype isa Nothing && sparsity isa Nothing
            J = mapreduce(calculate_Ji_forward, hcat, 1:maximum(colorvec))
            J = _mat(J)
        else
            @inbounds for color_i in 1:maximum(colorvec)
                if sparsity isa Nothing
                    dx = calculate_Ji_forward(color_i)
                    J = J + _make_Ji(J, eltype(x), dx, color_i, nrows, ncols)
                else
                    tmp = norm(vecx .* (colorvec .== color_i))
                    epsilon_c = compute_epsilon(
                        Val(:forward), sqrt(tmp), relstep, absstep, dir)
                    _vecx = @. vecx + epsilon_c * (colorvec == color_i)
                    _x = reshape(_vecx, axes(x))
                    vecfx1 = _vec(f(_x))
                    dx = (vecfx1-vecfx)/epsilon_c
                    Ji = _make_Ji(
                        J, rows_index, cols_index, dx, colorvec, color_i, nrows, ncols)
                    J = J + Ji
                end
            end
        end
    elseif fdtype == Val(:central)
        # Both halves of the central difference must perturb around the *current*
        # x. Reading the unperturbed components from `cache.x1` (issue #213) is
        # unsafe — the cache may have been built via `similar(x)` or reused at a
        # different x — so we always perturb around `vecx` directly.
        function calculate_Ji_central(i)
            local x_save, epsilon, _vecx1, _vecx, _x1, _x, vecfx1, vecfx0, dx
            x_save = ArrayInterface.allowed_getindex(vecx, i)
            epsilon = compute_epsilon(Val(:forward), x_save, relstep, absstep, dir)
            _vecx1 = setindex(vecx, x_save+epsilon, i)
            _vecx = setindex(vecx, x_save-epsilon, i)
            _x1 = reshape(_vecx1, axes(x))
            _x = reshape(_vecx, axes(x))
            vecfx1 = _vec(f(_x1))
            vecfx0 = _vec(f(_x))
            dx = (vecfx1-vecfx0)/(2epsilon)
            return dx
        end

        if jac_prototype isa Nothing && sparsity isa Nothing
            J = mapreduce(calculate_Ji_central, hcat, 1:maximum(colorvec))
            J = _mat(J)
        else
            @inbounds for color_i in 1:maximum(colorvec)
                if sparsity isa Nothing
                    dx = calculate_Ji_central(color_i)
                    J = J + _make_Ji(J, eltype(x), dx, color_i, nrows, ncols)
                else
                    tmp = norm(vecx .* (colorvec .== color_i))
                    epsilon_c = compute_epsilon(
                        Val(:forward), sqrt(tmp), relstep, absstep, dir)
                    _vecx1 = @. vecx + epsilon_c * (colorvec == color_i)
                    _vecx = @. vecx - epsilon_c * (colorvec == color_i)
                    _x1 = reshape(_vecx1, axes(x))
                    _x = reshape(_vecx, axes(x))
                    vecfx1 = _vec(f(_x1))
                    vecfx0 = _vec(f(_x))
                    dx = (vecfx1-vecfx0)/(2epsilon_c)
                    Ji = _make_Ji(
                        J, rows_index, cols_index, dx, colorvec, color_i, nrows, ncols)
                    J = J + Ji
                end
            end
        end
    elseif fdtype == Val(:complex) && returntype <: Real
        epsilon = eps(eltype(x))

        function calculate_Ji_complex(i)
            local x_save, _vecx, _x, vecfx_c, dx
            x_save = ArrayInterface.allowed_getindex(vecx, i)
            _vecx = setindex(complex.(vecx), x_save+im*epsilon, i)
            _x = reshape(_vecx, axes(x))
            vecfx_c = _vec(f(_x))
            dx = imag(vecfx_c)/epsilon
            return dx
        end

        if jac_prototype isa Nothing && sparsity isa Nothing
            J = mapreduce(calculate_Ji_complex, hcat, 1:maximum(colorvec))
            J = _mat(J)
        else
            @inbounds for color_i in 1:maximum(colorvec)
                if sparsity isa Nothing
                    dx = calculate_Ji_complex(color_i)
                    J = J + _make_Ji(J, eltype(x), dx, color_i, nrows, ncols)
                else
                    _vecx = @. vecx + im * epsilon * (colorvec == color_i)
                    _x = reshape(_vecx, axes(x))
                    vecfx_c = _vec(f(_x))
                    dx = imag(vecfx_c)/epsilon
                    Ji = _make_Ji(
                        J, rows_index, cols_index, dx, colorvec, color_i, nrows, ncols)
                    J = J + Ji
                end
            end
        end
    else
        fdtype_error(returntype)
    end
    J
end

"""
    finite_difference_jacobian!(
        J          :: AbstractMatrix,
        f,
        x          :: AbstractArray{<:Number},
        fdtype     :: Type{T1} = Val{:forward},
        returntype :: Type{T2} = eltype(x),
        f_in       :: Union{T2,Nothing}=nothing;
        relstep  = default_relstep(fdtype, eltype(x)),
        absstep  = relstep,
        colorvec = 1:length(x),
        sparsity = ArrayInterfaceCore.has_sparsestruct(J) ? J : nothing,
        dir      = true,
        batch    = false)

Cache-less. When `batch=true`, `f(FX, X)` is evaluated once with matrices whose
columns hold the perturbation points and corresponding outputs.
"""
function finite_difference_jacobian!(J,
        f,
        x,
        fdtype = Val(:forward),
        returntype = eltype(x),
        f_in = nothing;
        relstep = default_relstep(fdtype, eltype(x)),
        absstep = relstep,
        colorvec = 1:length(x),
        sparsity = (ArrayInterface.has_sparsestruct(J) || _is_sparse_matrix(J)) ? J : nothing,
        dir = true,
        batch::Bool = false)
    if batch
        fdtype_val = fdtype isa Type ? fdtype() : fdtype
        has_f_in = fdtype_val == Val(:forward) && !(f_in isa Nothing)
        cache = _make_batch_cache(x, size(J, 1), fdtype_val, returntype;
            inplace = Val(true), colorvec = colorvec, sparsity = sparsity,
            has_f_in = has_f_in)
        finite_difference_jacobian!(J, f, x, cache, f_in;
            relstep = relstep, absstep = absstep, colorvec = colorvec,
            sparsity = sparsity, dir = dir)
        return nothing
    end
    if f_in isa Nothing && fdtype == Val(:forward)
        if size(J, 1) == length(x)
            fx = zero(x)
        else
            fx = zeros(returntype, size(J, 1))
        end
        f(fx, x)
        cache = JacobianCache(x, fx, fdtype, returntype)
    elseif f_in isa Nothing
        cache = JacobianCache(x, fdtype, returntype)
    else
        cache = JacobianCache(x, f_in, fdtype, returntype)
    end
    finite_difference_jacobian!(J, f, x, cache, cache.fx; relstep = relstep,
        absstep = absstep, colorvec = colorvec, sparsity = sparsity, dir = dir)
end

function _findstructralnz(A::DenseMatrix)
    numnz = count(A .≠ 0)
    I = Vector{Int64}(undef, numnz)
    J = Vector{Int64}(undef, numnz)
    idx = 1
    for j in axes(A, 2)
        for i in axes(A, 1)
            if A[i, j] ≠ 0
                I[idx] = i
                J[idx] = j
                idx += 1
            end
        end
    end
    I, J
end

"""
    FiniteDiff.finite_difference_jacobian!(
        J     :: AbstractMatrix{<:Number},
        f,
        x     :: AbstractArray{<:Number},
        cache :: JacobianCache;
        relstep  = default_relstep(fdtype, eltype(x)),
        absstep  = relstep,
        colorvec = cache.colorvec,
        sparsity = cache.sparsity,
        dir      = true)

Cached.
"""
function finite_difference_jacobian!(
        J,
        f,
        x,
        cache::JacobianCache{T1, T2, T3, T4, cType, sType, fdtype, returntype},
        f_in = nothing;
        relstep = default_relstep(fdtype, eltype(x)),
        absstep = relstep,
        colorvec = cache.colorvec,
        sparsity = cache.sparsity,
        dir = true) where {T1, T2, T3, T4, cType, sType, fdtype, returntype}
    m, n = size(J)
    _color = reshape(colorvec, axes(x)...)

    x1, x2, fx, fx1 = cache.x1, cache.x2, cache.fx, cache.fx1
    copyto!(x1, x)
    vfx = _vec(fx)

    rows_index = nothing
    cols_index = nothing
    if _use_findstructralnz(sparsity)
        rows_index, cols_index = ArrayInterface.findstructralnz(sparsity)
    elseif sparsity isa DenseMatrix
        rows_index, cols_index = FiniteDiff._findstructralnz(sparsity)
    end

    if sparsity !== nothing
        fill_matrix!(J, false)
    end

    # fast path if J and sparsity are both AbstractSparseMatrix and have the same sparsity pattern
    sparseCSC_common_sparsity = _use_sparseCSC_common_sparsity(J, sparsity)

    if fdtype == Val(:forward)
        vfx1 = _vec(fx1)

        if f_in isa Nothing
            f(fx, x)
            vfx = _vec(fx)
        else
            vfx = _vec(f_in)
        end

        @inbounds for color_i in 1:maximum(colorvec)
            if sparsity isa Nothing
                x1_save = ArrayInterface.allowed_getindex(x1, color_i)
                epsilon = compute_epsilon(Val(:forward), x1_save, relstep, absstep, dir)
                ArrayInterface.allowed_setindex!(x1, x1_save + epsilon, color_i)
                f(fx1, x1)
                # J is dense, so either it is truly dense or this is the
                # compressed form of the coloring, so write into it.
                @. J[:, color_i] = (vfx1 - vfx) / epsilon
                # Now return x1 back to its original value
                ArrayInterface.allowed_setindex!(x1, x1_save, color_i)
            else # Perturb along the colorvec vector
                @. x2 = x1 * (_color == color_i)
                tmp = norm(x2)
                epsilon = compute_epsilon(Val(:forward), sqrt(tmp), relstep, absstep, dir)
                @. x1 = x1 + epsilon * (_color == color_i)
                f(fx1, x1)
                # J is a sparse matrix, so decompress on the fly
                @. vfx1 = (vfx1 - vfx) / epsilon
                if ArrayInterface.fast_scalar_indexing(x1)
                    if sparseCSC_common_sparsity
                        _colorediteration!(J, vfx1, colorvec, color_i, n)
                    else
                        _colorediteration!(
                            J, sparsity, rows_index, cols_index, vfx1, colorvec, color_i, n)
                    end
                else
                    #=
                    J.nzval[rows_index] .+= (colorvec[cols_index] .== color_i) .* vfx1[rows_index]
                    or
                    J[rows_index, cols_index] .+= (colorvec[cols_index] .== color_i) .* vfx1[rows_index]
                    += means requires a zero'd out start
                    =#
                    fast_jacobian_setindex!(
                        J, rows_index, cols_index, _color, color_i, vfx1)
                end
                # Now return x1 back to its original value
                @. x1 = x1 - epsilon * (_color == color_i)
            end
        end #for ends here
    elseif fdtype == Val(:central)
        vfx1 = _vec(fx1)
        @inbounds for color_i in 1:maximum(colorvec)
            if sparsity isa Nothing
                x_save = ArrayInterface.allowed_getindex(x, color_i)
                epsilon = compute_epsilon(Val(:central), x_save, relstep, absstep, dir)
                ArrayInterface.allowed_setindex!(x1, x_save + epsilon, color_i)
                f(fx1, x1)
                ArrayInterface.allowed_setindex!(x1, x_save - epsilon, color_i)
                f(fx, x1)
                @. J[:, color_i] = (vfx1 - vfx) / 2epsilon
                ArrayInterface.allowed_setindex!(x1, x_save, color_i)
            else # Perturb along the colorvec vector
                @. x2 = x1 * (_color == color_i)
                tmp = norm(x2)
                epsilon = compute_epsilon(Val(:central), sqrt(tmp), relstep, absstep, dir)
                @. x1 = x1 + epsilon * (_color == color_i)
                @. x = x - epsilon * (_color == color_i)
                f(fx1, x1)
                f(fx, x)
                @. vfx1 = (vfx1 - vfx) / 2epsilon
                if ArrayInterface.fast_scalar_indexing(x1)
                    if sparseCSC_common_sparsity
                        _colorediteration!(J, vfx1, colorvec, color_i, n)
                    else
                        _colorediteration!(
                            J, sparsity, rows_index, cols_index, vfx1, colorvec, color_i, n)
                    end
                else
                    fast_jacobian_setindex!(
                        J, rows_index, cols_index, _color, color_i, vfx1)
                end
                @. x1 = x1 - epsilon * (_color == color_i)
                @. x = x + epsilon * (_color == color_i)
            end
        end
    elseif fdtype==Val(:complex) && returntype<:Real
        epsilon = eps(eltype(x))
        @inbounds for color_i in 1:maximum(colorvec)
            if sparsity isa Nothing
                x1_save = ArrayInterface.allowed_getindex(x1, color_i)
                ArrayInterface.allowed_setindex!(x1, x1_save + im*epsilon, color_i)
                f(fx, x1)
                @. J[:, color_i] = imag(vfx) / epsilon
                ArrayInterface.allowed_setindex!(x1, x1_save, color_i)
            else # Perturb along the colorvec vector
                @. x1 = x1 + im * epsilon * (_color == color_i)
                f(fx, x1)
                @. vfx = imag(vfx) / epsilon
                if ArrayInterface.fast_scalar_indexing(x1)
                    if sparseCSC_common_sparsity
                        _colorediteration!(J, vfx, colorvec, color_i, n)
                    else
                        _colorediteration!(
                            J, sparsity, rows_index, cols_index, vfx, colorvec, color_i, n)
                    end
                else
                    fast_jacobian_setindex!(J, rows_index, cols_index, _color, color_i, vfx)
                end
                @. x1 = x1 - im * epsilon * (_color == color_i)
            end
        end
    else
        fdtype_error(returntype)
    end
    nothing
end

function resize!(cache::JacobianCache, i::Int)
    resize!(cache.x1, i)
    resize!(cache.fx, i)
    cache.fx1 !== nothing && resize!(cache.fx1, i)
    cache.colorvec = 1:i
    nothing
end

@inline fill_matrix!(J, v) = fill!(J, v)

@inline function fast_jacobian_setindex!(J, rows_index, cols_index, _color, color_i, vfx)
    @. void_setindex!((J,),
        getindex((J,), rows_index, cols_index) +
        (getindex((_color,), cols_index) == color_i) * getindex((vfx,), rows_index),
        rows_index,
        cols_index)
end
