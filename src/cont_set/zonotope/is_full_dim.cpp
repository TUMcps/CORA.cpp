// is_full_dim - whether a zonotope has a nonempty interior, and the subspace it spans
//
// The subspace is spanned by the leading left singular vectors of the generators.
//
// Syntax:
//           res = Z.is_full_dim();
//           res = Z.is_full_dim(tol);
//           [res, subspace] = Z.is_full_dim_subspace(tol);
//
// Inputs:
//           Z - a zonotope of dimension n
//           tol - singular values up to tol count as zero; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           res - true if the generators span the space
//           subspace - the identity if so, else an orthonormal basis of their span (n, r)
//
// See also: is_bounded, compact

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonotope/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the call is refused: a batch (a rank per zonotope).
void aux_check_inputs(const Tensor &G, const char *operation) {
    if (G.ndim() != 2) {
        CORA_FAIL(Error::not_supported, std::string(operation) + ": " +
                                            (std::string("a rank per zonotope: it supports a "
                                                         "single zonotope, not a batch")));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &G) {
    check_tol(tol_arg, G.dtype(), "is_full_dim");
    aux_check_inputs(G, "is_full_dim");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::is_full_dim(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, G_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, G_.dtype());
    // 2. full-dimensional: the generators span the space
    return nr_generators() > 0 && G_.matrix_rank(tol) == dim();
}

std::pair<bool, Tensor> Zonotope::is_full_dim_subspace(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, G_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, G_.dtype());
    // 2. dimension
    const int64_t n = dim();
    // 3. no generators: a point
    if (nr_generators() == 0) {
        return {n == 0, G_.zeros_like({n, 0})};
    }
    // 4. rank of the generators
    const int64_t rank = G_.matrix_rank(tol);
    // 5. full rank: the whole space
    if (rank == n) {
        return {true, G_.eye_like(n)};
    }
    // 6. the basis (n, r): the left singular vectors of the generators as columns
    return {false, G_.matrix_transpose().svd()[0].slice(-1, 0, rank)};
}

bool Zonotope::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
