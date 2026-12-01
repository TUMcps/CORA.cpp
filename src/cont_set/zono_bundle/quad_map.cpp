// quad_map - the quadratic map of a zonotope bundle, as CORA's zonoBundle.quadMap
//
// Every member goes through Zonotope::quad_map: an enclosure of the image of the intersection.
//
// Syntax:
//           ZonoBundle R = bundle.quad_map(Q);
//
// Inputs:
//           Q - the (n, n) matrices of the outputs
//
// Outputs:
//           R - the bundle of the images of the members
//
// See also: Zonotope::quad_map

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cont_set/zonotope/private/priv.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::quad_map are wrong.
void aux_check_inputs(const ZonoBundle &self, const std::vector<Tensor> &Q) {
    const std::string problem = priv_quad_map_problem(Q, self.dim());
    if (!(problem.empty())) CORA_FAIL(Error::dimension_mismatch, "quad_map: " + problem);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::quad_map(const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, Q);

    std::vector<Zonotope> mapped;
    mapped.reserve(Z_.size());
    for (const Zonotope &Z : Z_) mapped.push_back(Z.quad_map(Q));
    return ZonoBundle(std::move(mapped));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
