# Jacobians

Functions for computing Jacobian matrices of vector-valued functions.

## Function Types

Jacobians support the following function signatures:

- **Out-of-place**: `fx = f(x)` where both `x` and `fx` are vectors
- **In-place**: `f!(fx, x)` where `f!` modifies `fx` in-place

## Sparse Jacobians

FiniteDiff.jl provides efficient sparse Jacobian computation using graph coloring:

- Pass a `colorvec` of matrix colors to enable column compression
- Provide `sparsity` as a sparse (e.g. the default `SparseMatrixCSC`) 
  or structured matrix (`Tridiagonal`, `Banded`, etc.)
- Supports automatic sparsity pattern detection via ArrayInterfaceCore.jl
- Results are automatically decompressed unless `sparsity=nothing`

## Batched Jacobians

Pass `batch=true` to `finite_difference_jacobian` or `finite_difference_jacobian!`, or pass a preallocated `BatchJacobianCache`, to evaluate all perturbations in a single call:

- **Out-of-place**: `FX = f(X)` where each column of `X` is an input point and each column of `FX` is the corresponding output
- **In-place**: `f!(FX, X)` writes the corresponding output columns into `FX`

Perturbation and differencing are performed with vectorized broadcasts without scalar indexing, so `x` and the cache arrays can live on a GPU or other array type that disallows scalar indexing. Graph coloring (`colorvec`, `sparsity`, and `jac_prototype`) is supported.

For repeated evaluations, allocate a `BatchJacobianCache(x, fx, fdtype, returntype; inplace=Val(true), colorvec=..., sparsity=...)` (use `inplace=Val(false)` for out-of-place calls) and reuse it across calls.

## Performance Notes

- **Forward differences**: `O(n)` function evaluations, `O(h)` accuracy  
- **Central differences**: `O(2n)` function evaluations, `O(h²)` accuracy
- **Complex step**: `O(n)` function evaluations, machine precision accuracy
- **Sparse Jacobians**: Use graph coloring to reduce function evaluations significantly
- **Batched mode**: `1` function evaluation with `ncolors+1` columns (`:forward` without `f_in`), `ncolors` columns (`:forward` with `f_in` or `:complex`), or `2*ncolors` columns (`:central`)

For non-square Jacobians, specify the output vector `fx` when creating the cache to ensure proper sizing.

## Functions

```@docs
FiniteDiff.finite_difference_jacobian
FiniteDiff.finite_difference_jacobian!
```

## Cache

```@docs
FiniteDiff.JacobianCache
FiniteDiff.BatchJacobianCache
```