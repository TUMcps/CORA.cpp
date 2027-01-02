// linear_combination - a zonotope that contains the segments between two zonotopes
//
// The center is (c + c2) / 2; the generators are (G + G2) / 2, (G - G2) / 2 and (c - c2) / 2.
//
// Syntax:
//           Zres = Z.linear_combination(Z2);
//
// Inputs:
//           Z - a zonotope of dimension n with m generators
//           Z2 - the zonotope M Z + t: it shares its generator factors with Z (m generators)
//
// Outputs:
//           Zres - a zonotope with 2 m + 1 generators that contains conv(Z, Z2)
//
// Guarantee: outer
//
// See also: linear_map, plus

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/linComb.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::linear_combination are wrong.
void aux_check_inputs(int64_t elem_rank, const Zonotope &Z2, const Tensor &c, const Tensor &G) {
    if (!(elem_rank == 1 && Z2.elem_rank() == 1 && Z2.center().shape() == c.shape() &&
          Z2.generators().shape() == G.shape())) {
        CORA_FAIL(Error::dimension_mismatch, "Z2 must have the shapes of Z (center " +
                                                 shape_text(c.shape()) + ", generators " +
                                                 shape_text(G.shape()) + "), got " +
                                                 shape_text(Z2.center().shape()) + " and " +
                                                 shape_text(Z2.generators().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::linear_combination(const Zonotope &Z2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_, Z2, c_, G_);
    }

    // 1. shared part of matching generators, their difference, the distance of the centers
    auto [c, G] = Tensor::zonotope_linear_combination(c_, G_, Z2.center(), Z2.generators());
    // 2. zonotope: the means keep a factor that both sets have
    return priv_paired_ids({std::move(c), std::move(G)}, *this, Z2, nr_generators());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
