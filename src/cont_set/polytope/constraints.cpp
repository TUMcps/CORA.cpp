// constraints - the halfspace form of a polytope
//
// A polytope that holds halfspaces returns them. From the vertices: none (p = 0) is the row 0 <=
// -1; one vertex v is the equalities I x = v; in one dimension the bounds (or an equality for a
// point); otherwise the affine hull of the vertices as equalities and the facets of their hull
// inside it as inequalities with unit normals, each listed once in the order of its first vertices.
// Not a batch.
//
// Syntax:
//           C = P.constraints();
//           C.A, C.b, C.Ae, C.be;
//
// Inputs:
//           P - polytope of dimension n, not a batch
//
// Outputs:
//           C - the halfspaces: inequalities A x <= b and equalities Ae x = be
//
// See also: Polytope::box, Polytope::compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev
// CORA: contSet/@polytope/constraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/settings.h"
#include "global/blocks.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope::Constraints Polytope::constraints() const {
    // check inputs
    InputChecks checks;

    // 1. the halfspace form
    if (is_h_rep()) {
        return {A_, b_, Ae_, be_};
    }
    // 2. dimension
    const int64_t n = dim();
    // 3. no vertex: the empty set, which is the row 0 <= -1
    if (priv_has_no_vertices(*this)) {
        if (n == 0) {
            return {zeros_block(V_, 0, 0), V_.zeros_like({0}), zeros_block(V_, 0, 0),
                    V_.zeros_like({0})};
        }
        return {zeros_block(V_, 1, n), V_.zeros_like({1}) - 1.0, zeros_block(V_, 0, n),
                V_.zeros_like({0})};
    }
    // 4. the halfspaces of the vertices
    return priv_tensors_h(V_, priv_constraints_of_points(V_, priv_host_points(V_), n));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
