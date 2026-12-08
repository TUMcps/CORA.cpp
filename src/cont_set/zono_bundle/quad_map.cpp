// quad_map - the quadratic map of a zonotope bundle
//
// Every member goes through Zonotope::quad_map, so the result encloses the image of the
// intersection. The map is z_i = x' Q_i x.
//
// Syntax:
//           R = bundle.quad_map(Q);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           Q - the matrices Q_i (n, n) of the outputs, a list (Error::dimension_mismatch if they
//             do not fit)
//
// Outputs:
//           R - the bundle of the images of the members
//
// See also: Zonotope::quad_map

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::quad_map are wrong.
void aux_check_inputs(const ZonoBundle &self, const std::vector<Tensor> &Q) {
    const std::string problem = priv_quad_map_problem(Q, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::dimension_mismatch, "quad_map: " + problem);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::quad_map(const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Q);
    }

    // 1. the mapped members
    std::vector<Zonotope> mapped;
    // 2. room for one result per member
    mapped.reserve(Z_.size());
    // 3. each member mapped
    for (const Zonotope &Z : Z_) {
        mapped.push_back(Z.quad_map(Q));
    }
    // 4. the bundle
    return ZonoBundle(std::move(mapped));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
