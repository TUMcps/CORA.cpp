// linear_combination - a zonotope enclosing the segments between two zonotopes, as CORA's linComb
//
// The center is (c+c2)/2; the generators are (G+G2)/2, (G-G2)/2 and (c-c2)/2.
//
// Syntax:
//           Zres = Z.linear_combination(Z2);
//
// Inputs:
//           Z2 - zonotope Z2 = M*Z + t: it shares its generator factors with Z (m generators)
//
// Outputs:
//           Zres - encloses conv(Z, Z2) with 2m + 1 generators
//
// See also: linear_map, plus

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/linComb.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::linear_combination(const Zonotope &Z2) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(elem_rank_ == 1 && Z2.elem_rank() == 1 && Z2.center().shape() == c_.shape() &&
                   Z2.generators().shape() == G_.shape(),

               Error::dimension_mismatch, [&] {
                   return "linear_combination: Z2 must have the shapes of Z (center " +
                          shape_text(c_.shape()) + ", generators " + shape_text(G_.shape()) +
                          "), got " + shape_text(Z2.center().shape()) + " and " +
                          shape_text(Z2.generators().shape());
               });
    // end of input checks ---

    // the shared part of matching generators, how far apart they are, the distance of the centers
    auto [c, G] = Tensor::zonotope_linear_combination(c_, G_, Z2.center(), Z2.generators());
    return {std::move(c), std::move(G)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
