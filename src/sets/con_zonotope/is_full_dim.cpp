// is_full_dim - whether a constrained zonotope has a nonempty interior, and the subspace it spans
//
// The free directions are those that the equalities and the unit box leave to the factors. CORA
// tests rank(G null(A)) = n, which holds for a set that the unit box pins to a point and for an
// empty one; the factors that the programs fix are left out here (docs/cora-differences.md). While
// the programs are checked, is_full_dim is true only with a proof of an interior point
// (priv_interior_proved). Not a batch.
//
// Syntax:
//           res = cz.is_full_dim();
//           res = cz.is_full_dim(tol);
//           [res, subspace] = cz.is_full_dim_subspace(tol);
//
// Inputs:
//           tol - singular values up to tol count as zero; optional, default: the repository
//             tolerance
//
// Outputs:
//           res - true if the generators, restricted to the free directions, have rank n
//           subspace - the identity if so, else an orthonormal basis (n, r) of their span
//
// See also: is_bounded, Zonotope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Adrian Kulmburg
// CORA: contSet/@conZonotope/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the columns of Gf (n, k) span R^n up to tol, and the basis of their span.
std::pair<bool, Tensor> aux_span(const Tensor &Gf, int64_t n, double tol) {
    if (Gf.shape().back() == 0) {
        return {n == 0, Gf.zeros_like({n, 0})};
    }
    const int64_t rank = Gf.matrix_rank(tol);
    if (rank == n) {
        return {true, Gf.eye_like(n)};
    }
    return {false, Gf.svd()[0].slice(-1, 0, rank)};
}

/// The generators G N of the directions in which the set can move: the factors that are not fixed
/// by the constraints and the unit box, restricted to the null space of their constraint columns.
std::optional<Tensor> aux_free_generators(const ConZonotope &cz) {
    const HostConZonotope H = priv_host_con_zonotope(cz);
    if (priv_is_empty(H)) {
        return std::nullopt;
    }
    const auto [lo, hi] = priv_factor_ranges(H);
    std::vector<int64_t> free;
    for (int64_t j = 0; j < H.m; ++j) {
        if (hi[j] - lo[j] > numerics::kFixedFactor) {
            free.push_back(j);
        }
    }
    const Tensor G = select_columns(cz.generators().matrix_transpose(), free);
    if (free.empty()) {
        return G;
    }
    return G.matmul(null_space(select_columns(cz.A(), free)));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::is_full_dim_subspace are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c) {
    check_tol(tol_arg, c.dtype());
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a rank per set; it supports a single set, not a batch"));
    }
}

/// Raises if the inputs of ConZonotope::is_full_dim are wrong.
void aux_check_is_full_dim(const Tol &tol, const Tensor &c) { check_tol(tol, c.dtype()); }

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<bool, Tensor> ConZonotope::is_full_dim_subspace(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());

    // 2. dimension
    const int64_t n = dim();
    // 3. no constraint: the generators span
    if (A().shape()[0] == 0) {
        return aux_span(G_.matrix_transpose(), n, tol);
    }
    // 4. the free generators
    const std::optional<Tensor> free = aux_free_generators(*this);
    // 5. an empty set has no interior
    if (!free) {
        return {false, G_.matrix_transpose().zeros_like({n, 0})};
    }
    // 6. the span
    return aux_span(*free, n, tol);
}

bool ConZonotope::is_full_dim(Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_is_full_dim(tol, c_);
    }

    // 1. checked: only with a proof of an interior point
    if (linprog_checked()) {
        return priv_interior_proved(priv_host_con_zonotope(*this), resolve_tol(tol, c_.dtype()));
    }
    // 2. else by the rank of the generators
    return is_full_dim_subspace(tol).first;
}

bool ConZonotope::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
