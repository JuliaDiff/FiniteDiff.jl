module FiniteDiffSparseArraysExt

using SparseArrays
using FiniteDiff
using ArrayInterface

FiniteDiff._is_sparse_matrix(::AbstractSparseMatrix) = true
FiniteDiff._batch_dev_template(x::AbstractSparseMatrix) = nonzeros(x)
FiniteDiff._batch_device(x::AbstractSparseMatrix) = ArrayInterface.device(nonzeros(x))
FiniteDiff._fast_scalar_indexing(x::AbstractSparseMatrix) =
    FiniteDiff._fast_scalar_indexing(nonzeros(x))

function FiniteDiff._batch_sparsity_indices(sp::AbstractSparseMatrix)
    if sp isa SparseMatrixCSC
        return ArrayInterface.findstructralnz(sp)
    end
    colptr = Array(SparseArrays.getcolptr(sp))
    rowval = Array(rowvals(sp))
    rows = Int.(rowval)
    cols = Vector{Int}(undef, length(rows))
    n = length(colptr) - 1
    @inbounds for j in 1:n
        for k in colptr[j]:(colptr[j + 1] - 1)
            cols[k] = j
        end
    end
    rows, cols
end

function FiniteDiff._batch_decompress_cpu!(J::SparseMatrixCSC, sparsity::SparseMatrixCSC,
        rows_index, cols_index, dF, cv, sparseCSC_common_sparsity::Bool, inv_eps)
    if sparseCSC_common_sparsity
        rowvals_J = rowvals(J)
        nzval_J = nonzeros(J)
        @inbounds for col in axes(J, 2)
            c = cv[col]
            if c > 0
                for spidx in nzrange(J, col)
                    r = rowvals_J[spidx]
                    nzval_J[spidx] = inv_eps === nothing ? dF[r, c] : imag(dF[r, c]) * inv_eps
                end
            else
                for spidx in nzrange(J, col)
                    nzval_J[spidx] = false
                end
            end
        end
        return nothing
    end
    FiniteDiff.fill_matrix!(J, false)
    rowvals_s = rowvals(sparsity)
    @inbounds for col in axes(sparsity, 2)
        c = cv[col]
        if c > 0
            for spidx in nzrange(sparsity, col)
                r = rowvals_s[spidx]
                J[r, col] = inv_eps === nothing ? dF[r, c] : imag(dF[r, c]) * inv_eps
            end
        end
    end
    nothing
end

function FiniteDiff._batch_decompress_cpu!(J::SparseMatrixCSC, sparsity,
        rows_index, cols_index, dF, cv, sparseCSC_common_sparsity::Bool, inv_eps)
    FiniteDiff.fill_matrix!(J, false)
    @inbounds for i in 1:length(cols_index)
        c = cv[cols_index[i]]
        if c > 0
            r = rows_index[i]
            J[r, cols_index[i]] = inv_eps === nothing ? dF[r, c] : imag(dF[r, c]) * inv_eps
        end
    end
    nothing
end

function FiniteDiff._batch_decompress_cpu!(J, sparsity::SparseMatrixCSC,
        rows_index, cols_index, dF, cv, sparseCSC_common_sparsity::Bool, inv_eps)
    FiniteDiff.fill_matrix!(J, false)
    rowvals_s = rowvals(sparsity)
    @inbounds for col in axes(sparsity, 2)
        c = cv[col]
        if c > 0
            for spidx in nzrange(sparsity, col)
                r = rowvals_s[spidx]
                J[r, col] = inv_eps === nothing ? dF[r, c] : imag(dF[r, c]) * inv_eps
            end
        end
    end
    nothing
end

function FiniteDiff._batch_decompress_gpu!(J::AbstractSparseMatrix, sparsity,
        dF, rows_dev, cols_dev, cv_dev)
    nz = nonzeros(J)
    length(nz) == length(rows_dev) || throw(DimensionMismatch(
        "Sparse Jacobian has $(length(nz)) stored entries, expected $(length(rows_dev))"))
    @. nz = FiniteDiff._batch_scatter_val((dF,), rows_dev, cols_dev, (cv_dev,))
    nothing
end

# jacobians.jl
function FiniteDiff._make_Ji(::SparseMatrixCSC, rows_index, cols_index, dx, colorvec, color_i, nrows, ncols)
    pick_inds = [i for i in 1:length(rows_index) if colorvec[cols_index[i]] == color_i]
    rows_index_c = rows_index[pick_inds]
    cols_index_c = cols_index[pick_inds]
    Ji = sparse(rows_index_c, cols_index_c, dx[rows_index_c], nrows, ncols)
    Ji
end

function FiniteDiff._make_Ji(::SparseMatrixCSC, xtype, dx, color_i, nrows, ncols)
    Ji = sparse(1:nrows, fill(color_i, nrows), dx, nrows, ncols)
    Ji
end

@inline function FiniteDiff._colorediteration!(J, sparsity::SparseMatrixCSC, rows_index, cols_index, vfx, colorvec, color_i, ncols)
    for col_index in 1:ncols
        if colorvec[col_index] == color_i
            for row_index in view(sparsity.rowval, sparsity.colptr[col_index]:sparsity.colptr[col_index+1]-1)
                J[row_index, col_index] = vfx[row_index]
            end
        end
    end
end

@inline FiniteDiff.fill_matrix!(J::AbstractSparseMatrix, v) = fill!(nonzeros(J), v)

@inline function FiniteDiff.fast_jacobian_setindex!(J::AbstractSparseMatrix, rows_index, cols_index, _color, color_i, vfx)
    @. FiniteDiff.void_setindex!((J.nzval,), getindex((J.nzval,), rows_index) + (getindex((_color,), cols_index) == color_i) * getindex((vfx,), rows_index), rows_index)
end

# iteration_utils.jl
## fast version for the case where J and sparsity have the same sparsity pattern
@inline function FiniteDiff._colorediteration!(Jsparsity::SparseMatrixCSC, vfx, colorvec, color_i, ncols)
    for col_index in 1:ncols
        if colorvec[col_index] == color_i
            for spidx in nzrange(Jsparsity, col_index)
                row_index = Jsparsity.rowval[spidx]
                Jsparsity.nzval[spidx] = vfx[row_index]
            end
        end
    end
end

FiniteDiff._use_findstructralnz(::SparseMatrixCSC) = false

FiniteDiff._use_sparseCSC_common_sparsity(J::SparseMatrixCSC, sparsity::SparseMatrixCSC) =
    ((J.colptr == sparsity.colptr) && (J.rowval == sparsity.rowval))


end
