// project - the projection of a zonotope bundle onto some coordinates
//
// Every member is projected on its own: an enclosure of the projection of the intersection.
//
// Syntax:
//           R = bundle.project(dims);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           dims - the coordinates to keep, 0-based, in the order they should appear
//
// Outputs:
//           R - the bundle of the projected members
//
// See also: Zonotope::project

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set ZonoBundle::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the projected members
    std::vector<Zonotope> projected;
    // 2. room for one result per member
    projected.reserve(Z_.size());
    // 3. each member projected
    for (const Zonotope &Z : Z_) {
        projected.push_back(Z.project(dims).as<Zonotope>());
    }
    // 4. the bundle
    return ZonoBundle(std::move(projected));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
