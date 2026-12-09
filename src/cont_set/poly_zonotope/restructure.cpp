// restructure - a polynomial zonotope without independent generators that contains the set
//
// The independent generators are boxed into one generator per coordinate, the sum of their
// magnitudes added from the last generator to the first. Every dependent generator is kept. The
// intervals are made dependent: each gets a factor of its own with a fresh identifier above those
// of the set, as does a zero generator per coordinate (the empty error interval of the rounding).
// So the result has the h dependent generators and 2 n new ones, no independent generators, and the
// dependency of the kept generators stays. A restructuring by a zonotope enclosure reduced by a
// method of the caller's choice is not available (docs/cora-differences.md).
//
// Syntax:
//           S = pZ.restructure();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           S - a polynomial zonotope that contains the set, dependent generators (h + 2 n, n)
//
// See also: reduce, no_indep

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/restructure.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <utility>
#include <vector>


namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The radius of the independent part, the sum from the last generator to the first.
Tensor aux_radius(const Tensor &c, const Tensor &GI) {
    Tensor radius = c.zeros_like();
    for (int64_t j = GI.shape()[0]; j-- > 0;) {
        radius = GI.slice(-2, j, j + 1).squeeze(-2).abs() + radius;
    }
    return radius;
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::restructure() const {
    // check inputs
    InputChecks checks;

    // 1. the intervals and the zero columns of the error interval, each on a factor of its own
    const int64_t n = dim(), k = 2 * n;
    // 2. the radius of the independent part
    const Tensor radius = aux_radius(c_, GI_);
    // 3. fresh identifiers above those of the set
    std::vector<int64_t> id = priv_append_fresh_ids(id_, k);
    // 4. one unit exponent column per new factor
    Exponents E = priv_padded_exponents(E_, id_.size(), k);
    // 5. the intervals as diagonal generators, then the zero columns of the empty error interval
    return {c_,
            Tensor::concat({G_, radius.expand_dims(-1).diag(), c_.zeros_like({n, n})}, -2),
            GI_.zeros_like({0, n}),
            std::move(E),
            std::move(id),
            detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
