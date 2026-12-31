// priv_check_set - the check of the set that an own method returned
//
// Only what is cheap: the dimension and NaN, and for an outer enclosure of boxes or points that its
// box holds theirs. That the result encloses what it should is not checked further.
//
// Syntax:
//           priv_check_set(name, Z, n);
//           priv_check_set(name, cz, n);
//           priv_check_set(name, E, n);
//           priv_check_set(name, P, n);
//           priv_check_set_holds(name, R, inner);
//
// Inputs:
//           name - any string: the name of the own method
//           Z - the set it returned, a zonotope
//           cz - a constrained zonotope
//           E - an ellipsoid
//           P - a polytope
//           R - the zonotope that has to hold the box
//           n - the dimension it has to have
//           inner - a box that R has to hold (n)
//
// See also: priv_check_set.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_check_set.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <initializer_list>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for another dimension than n, or a NaN in one of the tensors of the set.
void aux_check(const std::string &name, int64_t dim, int64_t n,
               std::initializer_list<Tensor> data) {
    priv_require_result(dim == n, name,
                        "a set of dimension " + std::to_string(dim) + ", not " + std::to_string(n));
    for (const Tensor &t : data) {
        priv_require_result(!t.defined() || t.numel() == 0 || t.isnan().max().item() == 0, name,
                            "a set with NaN entries");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_set(const std::string &name, const Zonotope &R, int64_t n) {
    // 1. center and generators
    aux_check(name, R.dim(), n, {R.center(), R.generators()});
}

void priv_check_set(const std::string &name, const ConZonotope &R, int64_t n) {
    // 1. center and generators
    aux_check(name, R.dim(), n, {R.c(), R.generators()});
}

void priv_check_set(const std::string &name, const Ellipsoid &R, int64_t n) {
    // 1. center and shape
    aux_check(name, R.dim(), n, {R.q(), R.Q()});
}

void priv_check_set(const std::string &name, const Polytope &R, int64_t n) {
    // 1. the form that it has
    aux_check(name, R.dim(), n, {R.is_h_rep() ? R.A() : R.V(), R.is_h_rep() ? R.b() : Tensor()});
}

void priv_check_set_holds(const std::string &name, const Zonotope &R, const Interval &inner) {
    // 1. the box of the result
    const Interval box = R.interval();
    const double tol = default_tol(R.center().dtype());
    const Tensor low = (inner.inf().abs() + 1.0) * tol, high = (inner.sup().abs() + 1.0) * tol;
    // 2. it holds the box
    const bool held = box.inf().less_equal(inner.inf() + low).min().item() != 0 &&
                      box.sup().greater_equal(inner.sup() - high).min().item() != 0;
    priv_require_result(held, name, "a set that does not hold what it has to enclose");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
