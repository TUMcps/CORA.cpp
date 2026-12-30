// zono_bundle - the zonotope bundle of a bounded polytope
//
// For every row a of [A; Ae; -Ae] an orthonormal basis B with first vector a / |a| (Gram-Schmidt)
// gives the box around the vertices in the coordinates B; B times that box is a
// zonotope with the strip along a, and the intersection of all of them is the polytope. R^n, an
// unbounded set and the empty set are Error::special_error. Not a batch.
//
// Syntax:
//           zB = P.zono_bundle();
//
// Inputs:
//           P - bounded polytope of dimension n, not a batch
//
// Outputs:
//           zB - the bundle with one zonotope per row
//
// See also: Polytope::zonotope, ZonoBundle::ZonoBundle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@polytope/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/gram_schmidt.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope B box(B' V) for the vertices V (n, p), columns, and the basis B (n, n).
Zonotope aux_strip(const Tensor &V, const Tensor &B) {
    const Tensor coordinates = B.matrix_transpose().matmul(V);
    const Interval box(coordinates.min(-1), coordinates.max(-1));
    return box.zonotope().linear_map(B);
}


/// A polytope in halfspace form as a constrained zonotope that holds it.
std::vector<HeldSet> aux_held(const Polytope &P) {
    return {{priv_host_con_zonotope(P.con_zonotope("exact:supportFunc"))}};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::zono_bundle are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &like) {
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single polytope, not a batch"));
    }
    if (!(!priv_is_fullspace(self) && priv_polytope_solver_bounded(self))) {
        CORA_FAIL(Error::special_error,
                  std::string("Polytope is unbounded and can therefore not be converted "
                              "into a zonotope bundle."));
    }
}

/// Fails for a set without vertices: it is no zonotope bundle.
void aux_require_vertices(const Rows &vertices) {
    if (vertices.empty()) {
        CORA_FAIL(Error::special_error, std::string("The empty set is no zonotope bundle."));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle Polytope::zono_bundle() const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, is_h_rep() ? A_ : V_);
        priv_check_range({A_, b_, Ae_, be_, V_});
    }

    // 1. the backend of the points
    const Tensor &like = is_h_rep() ? A_ : V_;
    // 2. the vertices
    const Rows vertices = priv_polytope_vertices(*this);
    // 3. a set without vertices is no bundle
    aux_require_vertices(vertices);
    // 4. the vertices as columns
    const Tensor V = priv_points_tensor(like, dim(), vertices).matrix_transpose();
    // 5. one strip per row of [A; Ae; -Ae]
    const HostH H = priv_host_h(constraints());
    // 6. the strips
    std::vector<Zonotope> strips;
    // 7. one per row
    for (const Row &a : priv_equality_to_inequality(H).first) {
        strips.push_back(
            aux_strip(V, priv_points_tensor(like, dim(), gram_schmidt(a)).matrix_transpose()));
    }
    // 8. the bundle
    const ZonoBundle B(strips);
    // 9. checked: each strip is proved to hold the halfspace form
    return linprog_checked() && is_h_rep() ? priv_proved_to_hold(B, aux_held(*this)) : B;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
