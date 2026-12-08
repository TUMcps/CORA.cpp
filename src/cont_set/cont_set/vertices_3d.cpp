// vertices_3d - the vertices of a three-dimensional set
//
// The class lists its corners, or points on its surface for a set with a curved boundary (an
// ellipsoid by 200 points of a sphere, a capsule by two spheres of 200 points). The points are in
// no particular order. Error::not_supported for a set that is not three-dimensional or is a set of
// matrices; project it first.
//
// Syntax:
//           V = S.vertices_3d();
//
// Inputs:
//           S - a three-dimensional set
//
// Outputs:
//           V - the points of each batch member (std::vector of Point3)
//
// See also: vertices, project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/vertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_matrix_set.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::vertices_3d are wrong.
void aux_check_inputs(const ContSet &self) {
    if (!(self.dim() == 3 && !priv_is_matrix_set(self))) {
        CORA_FAIL(Error::not_supported,
                  "vertices_3d: needs a three-dimensional set of vectors, (&self) one has " +
                      std::to_string(self.dim()) +
                      " dimensions; project it first, e.g. S.project({0, 1, 2})");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Point3>> ContSet::vertices_3d() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return vertices_3d_impl();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
