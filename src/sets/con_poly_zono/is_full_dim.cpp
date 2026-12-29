// is_full_dim - whether a constrained polynomial zonotope has the dimension of its space
//
// True only with a certificate of an interior point (CORALean ConPolyZono.isFullDim_sound): the
// factors alpha = 0 satisfy the constraints, so that the set holds the zonotope of its independent
// generators about a point of its polynomial part, and these span R^n (the ball certificate of
// PolyZonotope::is_full_dim). False for every other set, which may still be full-dimensional:
// CORA tests the rank of all generators, which is necessary only and accepts the arc
// x = (a, a^2) (CORALean ConPolyZono.isFullDim_cora_counterexample).
//
// Syntax:
//           bool res = cPZ.is_full_dim();
//           bool res = cPZ.is_full_dim(tol);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope
//           tol - how far A alpha^E = b may be off at alpha = 0; optional, default 0: a proof
//
// Outputs:
//           res - whether the set is proven to have an interior point
//
// See also: representsa, PolyZonotope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       17-December-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether alpha = 0 satisfies A alpha^E = b: the monomials without a factor are 1, the others 0.
bool aux_zero_is_feasible(const Tensor &A, const Tensor &b, const Exponents &E, double tol) {
    const std::vector<double> a = A.data(), offset = b.data();
    for (std::size_t i = 0; i < offset.size(); ++i) {
        double sum = 0;
        for (std::size_t j = 0; j < E.size(); ++j) {
            if (std::all_of(E[j].begin(), E[j].end(), [](int e) { return e == 0; })) {
                sum += a[i * E.size() + j];
            }
        }
        if (!within_tol(sum, offset[i], tol)) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::is_full_dim_impl(Tol tol) const {
    // 1. alpha = 0 is a point of the constraints, exactly unless the caller gives a tolerance
    const Tol slack = tol || current_tolerance() ? tol : Tol(0.0);
    // 2. else nothing is shown
    if (!aux_zero_is_feasible(A(), b(), constraint_exponents(), resolve_tol(slack, c().dtype()))) {
        return false;
    }
    // 3. the independent generators about it span a box
    return PolyZonotope(c(), c().zeros_like({0, dim()}), independent_generators(), {}, {})
        .is_full_dim(tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
