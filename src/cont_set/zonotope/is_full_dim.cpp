// is_full_dim - whether a zonotope has a nonempty interior, and the subspace it spans
//
// The basis are the leading left singular vectors of the generators.
//
// Syntax:
//           res = Z.is_full_dim();   res = Z.is_full_dim(tol);
//           [res, subspace] = Z.is_full_dim_subspace(tol);
//
// Inputs:
//           tol - singular values up to tol count as zero; default: the repository tolerance
//
// Outputs:
//           res - true if the generators span the space
//           subspace - the identity if so, else an orthonormal basis (n, r) of their span
//
// See also: is_bounded, compact

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonotope/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tolerance.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Why the call is refused, if it is: a batch (a rank per zonotope).
Refusal aux_refusal(const Tensor &G) {
    if (G.ndim() != 2)
        return std::pair{Error::not_supported, std::string("a rank per zonotope: it supports a "
                                                           "single zonotope, not a batch")};
    return std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::is_full_dim(Tol tol_arg) const {
    detail::InputChecks checks; // ---
    const double tol = resolve_tol(checks, tol_arg, G_.dtype(), "is_full_dim");
    const Refusal refusal = aux_refusal(G_);
    CORA_CHECK(!refusal, refusal->first, [&] { return "is_full_dim: " + refusal->second; });
    // end of input checks ---

    return nr_generators() > 0 && G_.matrix_rank(tol) == dim();
}

std::pair<bool, Tensor> Zonotope::is_full_dim_subspace(Tol tol_arg) const {
    detail::InputChecks checks; // ---
    const double tol = resolve_tol(checks, tol_arg, G_.dtype(), "is_full_dim");
    const Refusal refusal = aux_refusal(G_);
    CORA_CHECK(!refusal, refusal->first, [&] { return "is_full_dim: " + refusal->second; });
    // end of input checks ---

    const int64_t n = dim();
    if (nr_generators() == 0) return {n == 0, G_.zeros_like({n, 0})};
    const int64_t rank = G_.matrix_rank(tol);
    if (rank == n) return {true, G_.eye_like(n)};
    // the basis (n, r): the left singular vectors of CORA's columns
    return {false, G_.matrix_transpose().svd()[0].slice(-1, 0, rank)};
}

bool Zonotope::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
