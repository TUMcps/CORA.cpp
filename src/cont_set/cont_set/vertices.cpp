// vertices - the vertices of a two-dimensional set, checked, as CORA's contSet.vertices
//
// Syntax:
//           V = S.vertices();
//
// Inputs:
//           S - two-dimensional set
//
// Outputs:
//           V - one polygon per batch member, its corners counter-clockwise
//
// See also: project, Zonotope::vertices_impl

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/vertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_matrix_set.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::vertices are wrong.
void aux_check_inputs(const ContSet &self) {
    if (!(self.dim() == 2 && !priv_is_matrix_set(self))) {
        CORA_FAIL(Error::not_supported,
                  "vertices: needs a two-dimensional set of vectors, (&self) one has " +
                      std::to_string(self.dim()) +
                      " dimensions; project it first, e.g. S.project({0, 1})");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Outline> ContSet::vertices() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return vertices_impl();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
