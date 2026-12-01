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

// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/vertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_matrix_set.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

std::vector<Outline> ContSet::vertices() const {
    detail::InputChecks checks; // ---
    CORA_CHECK(dim() == 2 && !priv_is_matrix_set(*this), Error::not_supported, [&] {
        return "vertices: needs a two-dimensional set of vectors, this one has " +
               std::to_string(dim()) + " dimensions; project it first, e.g. S.project({0, 1})";
    });
    checks.hand_over();
    // end of input checks ---

    return vertices_impl();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
