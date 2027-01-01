// is_intersecting - whether a polynomial zonotope may meet a polytope
//
// There is no exact test. The set is replaced by the zonotope that contains it, and the answer is
// false, which is certain, if one inequality a_i'x <= b_i of the polytope is violated by every
// point of that zonotope (b_i is below the lower end of the range of a_i'x), or if an equality c'x
// = d lies outside the range of c'x, widened by tol. Otherwise the answer is true, which says
// nothing. Both values of method give this answer.
//
// Syntax:
//           res = pZ.is_intersecting(P);
//           res = pZ.is_intersecting(P, tol);
//           res = pZ.is_intersecting(P, method);
//           res = pZ.is_intersecting(P, method, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           P - a polytope of dimension n
//           method - how the intersection is decided:
//             "exact" (default)   the test above
//             "approx"            the same as "exact": the set has one algorithm
//           tol - how far the range of an equality's row c'x is widened (of the row, no distance in
//             the max norm: not scaled by |c|_1); optional, default: 0, or the
//             tolerance of an enclosing ToleranceScope. A positive tol relaxes
//
// Outputs:
//           res - false only if the sets do not intersect; Error::dimension_mismatch if the
//             dimensions differ
//
// See also: zonotope, Specification::check

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv.h" // IWYU pragma: keep

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The range of every row a'x over the zonotope Z: the interval enclosure of its image A Z.
std::pair<std::vector<double>, std::vector<double>> aux_range(const Zonotope &Z, const Tensor &A) {
    const Interval box = Z.linear_map(A).interval();
    return {box.inf().data(), box.sup().data()};
}

/// Whether the zonotope can satisfy every inequality A x <= b of the polytope.
bool aux_inequalities_hold(const Zonotope &Z, const Polytope &P) {
    if (P.A().shape()[0] == 0) {
        return true;
    }
    const auto [lo, hi] = aux_range(Z, P.A());
    const std::vector<double> b = P.b().data();
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (b[i] < lo[i]) {
            return false;
        }
    }
    return true;
}

/// Whether the zonotope can satisfy every equality Ae x = be of the polytope, up to tol.
bool aux_equalities_hold(const Zonotope &Z, const Polytope &P, double tol) {
    if (P.Ae().shape()[0] == 0) {
        return true;
    }
    const auto [lo, hi] = aux_range(Z, P.Ae());
    const std::vector<double> be = P.be().data();
    for (std::size_t i = 0; i < be.size(); ++i) {
        if (be[i] < lo[i] - tol || be[i] > hi[i] + tol) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::is_intersecting are wrong.
void aux_check_inputs(const PolyZonotope &self, const Tol &tol_arg, const Tensor &c,
                      const Polytope &P) {
    check_tol(tol_arg, c.dtype());
    if (!(P.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(P.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool PolyZonotope::is_intersecting(const Polytope &P, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, P);
    }

    // 1. no tolerance unless given here or by a ToleranceScope
    const double tol = tol_arg || current_tolerance() ? resolve_tol(tol_arg, c_.dtype()) : 0.0;
    // 2. the enclosing zonotope
    const Zonotope Z = priv_zonotope(*this);
    // 3. the inequalities
    if (!aux_inequalities_hold(Z, P)) {
        return false;
    }
    // 4. the equalities
    return aux_equalities_hold(Z, P, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
