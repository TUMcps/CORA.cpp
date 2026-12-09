// intersect - the intersection of a polytope with a polytope, an interval or a point
//
// The intersection is exact, as halfspaces: the inequalities of both sets stacked, and the
// equalities. A vertex polytope is converted to halfspaces first, which is not possible in a batch.
// R^n is neutral. A point gives itself as a vertex polytope if P holds it, else the empty set.
//
// Syntax:
//           Pres = P.intersect(P2);
//           Pres = P.intersect(I);
//           Pres = P.intersect(p);
//           Pres = P.intersect(p, tol);
//
// Inputs:
//           P - polytope of dimension n
//           P2 - polytope of dimension n
//           I - interval of dimension n
//           p - point (n)
//           tol - how far the point may lie outside P; optional, default: the repository tolerance
//
// Outputs:
//           Pres - the intersection
//
// See also: cart_prod, Polytope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Shapes and checks -------------------------------------------------------------------------------

/// The tensor that holds the data of the polytope: its halfspaces' matrix or its vertices.
const Tensor &aux_data(const Polytope &P) { return P.is_h_rep() ? P.A() : P.V(); }

/// Raises if the intersection is refused: the sets must share a dimension and a batch shape.
void aux_check_inputs(const Polytope &P1, const Polytope &P2) {
    if (P1.dim() != P2.dim()) {
        CORA_FAIL(Error::dimension_mismatch, "intersect: the sets differ in dimension, " +
                                                 std::to_string(P1.dim()) + " and " +
                                                 std::to_string(P2.dim()));
    }
    const std::vector<int64_t> a = aux_data(P1).shape(), b = aux_data(P2).shape();
    if (a.size() != b.size() || !std::equal(a.begin(), a.end() - 2, b.begin())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "intersect: the sets must have the same batch shape, got " + shape_text(a) +
                      " and " + shape_text(b));
    }
}

/// The intersection of two polytopes: R^n is neutral, else the rows stack.
Polytope aux_intersect(const Polytope &P, const Polytope &S) {
    if (priv_is_fullspace(S)) {
        return P;
    }
    if (priv_is_fullspace(P)) {
        return S;
    }
    const Polytope::Constraints C1 = P.constraints(), C2 = S.constraints();
    return {Tensor::concat({C1.A, C2.A}, -2), Tensor::concat({C1.b, C2.b}, -1),
            Tensor::concat({C1.Ae, C2.Ae}, -2), Tensor::concat({C1.be, C2.be}, -1)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::intersect are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &p) {
    check_tol(tol_arg, aux_data(self).dtype(), "intersect");
    const bool point = p.defined() && p.ndim() == 1 && p.size(-1) == self.dim();
    if (!(point)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "intersect: the point must be a vector (" + std::to_string(self.dim()) +
                      "), got the shape " +
                      (p.defined() ? shape_text(p.shape()) : std::string("()")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The intersections -------------------------------------------------------------------------------

Polytope Polytope::intersect(const Polytope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the intersection
    return aux_intersect(*this, S);
}

Polytope Polytope::intersect(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I.polytope());
    }

    // 1. an interval is the polytope of its bounds
    const Polytope S = I.polytope();
    // 2. the intersection
    return aux_intersect(*this, S);
}

Polytope Polytope::intersect(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, aux_data(*this).dtype());

    // 2. the intersection with a point is the point if it is in the set, else nothing
    if (contains(p, "exact", tol).all()) {
        return Polytope(p.expand_dims(0));
    }
    // 3. nothing
    return empty(dim());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
