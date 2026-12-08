// restructure - a polynomial zonotope without independent generators, as CORALean's restructure
//
// The independent generators are boxed into one generator per coordinate (the row sums of their
// magnitudes, added from the last generator to the first, as CORALean's reduceBy), every
// dependent generator is kept, and the boxes are made dependent: each gets a factor of its own
// (a fresh identifier above all of the set), as does a zero column per coordinate (CORALean's
// absorbRounding of the empty error box). The result has no independent generators and contains
// the set; the dependency of the kept generators is kept. CORA's restructure(pZ, method, order)
// instead builds a zonotope enclosure, reduced by a technique of the user's choice
// (docs/cora-differences.md).
//
// Syntax:
//           S = pZ.restructure();
//
// Inputs:
//           -
//
// Outputs:
//           S - a polynomial zonotope that contains the set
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

    // 1. the boxes and the zero columns of the error box, each on a factor of its own
    const int64_t n = dim(), k = 2 * n;
    // 2. the radius of the independent part
    const Tensor radius = aux_radius(c_, GI_);
    // 3. fresh identifiers above those of the set
    std::vector<int64_t> id = priv_append_fresh_ids(id_, k);
    // 4. one unit exponent column per new factor
    Exponents E = priv_padded_exponents(E_, id_.size(), k);
    // 5. the boxes as diagonal generators, then the zero columns of the empty error box
    return {c_,
            Tensor::concat({G_, radius.expand_dims(-1).diag(), c_.zeros_like({n, n})}, -2),
            GI_.zeros_like({0, n}),
            std::move(E),
            std::move(id),
            detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
