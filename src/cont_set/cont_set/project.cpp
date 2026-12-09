// project - the projection of a set onto some of its coordinates
//
// The coordinates are kept in the order of dims, a coordinate may repeat where the class allows it.
// The projection is exact for a zonotope, a capsule, an ellipsoid, an interval, a polytope and a
// constrained zonotope, and an enclosure for a bundle (member by member). Error::wrong_value for no
// dimension or one outside 0..n-1, and Error::not_supported for an interval matrix.
//
//           P = {x(dims) | x in S}
//
// Syntax:
//           P = S.project(dims);
//
// Inputs:
//           S - a set of dimension n
//           dims - the coordinates to keep, 0-based, each in 0..n-1
//
// Outputs:
//           P - the projected set of dimension len(dims)
//
// See also: vertices, Zonotope::project_impl

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_matrix_set.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::project are wrong.
void aux_check_inputs(const ContSet &self, ClassId id, const std::vector<int64_t> &dims) {
    // only an interval is projected here as a matrix: a matrix zonotope refuses in its own project
    if (!(id != ClassId::interval || !priv_is_matrix_set(self))) {
        CORA_FAIL(Error::not_supported,
                  std::string("project: needs a set of vectors, not an interval matrix"));
    }
    if (!(!dims.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("project: name at least one dimension, e.g. {0, 1}"));
    }
    for (const int64_t d : dims) {
        if (!(d >= 0 && d < self.dim())) {
            CORA_FAIL(Error::wrong_value, "project: the dimension " + std::to_string(d) +
                                              " is outside 0.." + std::to_string(self.dim() - 1) +
                                              " (dimensions are 0-based)");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::project(const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, id_, dims);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return project_impl(dims);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
