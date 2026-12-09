// less_equal - whether a polytope is contained in a set
//
// P <= S is S.contains(P). The polytope is tested by its vertices (an unbounded one is in no
// bounded set, the empty set is in every set), so S is a polytope, an interval, a zonotope, a
// constrained zonotope, a bundle, the whole space or the empty set; any other set is
// Error::not_supported.
//
// Syntax:
//           res = P.less_equal(S);
//           res = P.less_equal(S, tol);
//
// Inputs:
//           P - polytope of dimension n
//           S - the set that should contain P, of dimension n
//           tol - how far P may reach out of S; optional, default: the repository tolerance
//
// Outputs:
//           res - whether S contains P
//
// See also: Polytope::contains, Polytope::isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev
// CORA: contSet/@polytope/le.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the set S contains the (nonempty, bounded) polytope P, by its vertices.
bool aux_contains_vertices(const ContSet &S, const Polytope &P, double tol) {
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    const Tensor points = priv_points_tensor(like, P.dim(), priv_polytope_vertices(P));
    switch (S.class_id()) {
    case ClassId::polytope:
        return static_cast<const Polytope &>(S).contains(points, "exact", tol).all();
    case ClassId::interval:
        return static_cast<const Interval &>(S).contains(points, tol).all();
    case ClassId::zonotope:
        return static_cast<const Zonotope &>(S).contains(points, "exact", tol).all();
    case ClassId::con_zonotope:
        return static_cast<const ConZonotope &>(S).contains(points, "exact", tol).all();
    case ClassId::zono_bundle:
        return static_cast<const ZonoBundle &>(S).contains(points, "exact", tol).all();
    default:
        CORA_FAIL(Error::not_supported,
                  "less_equal: no containment of a polytope in a " + S.class_name() + " yet");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// Whether P is in S where the sets decide it: the whole space holds every set, the empty set
/// only the empty set, a polytope by containment; nothing for the others.
std::optional<bool> aux_decided(const Polytope &P, const ContSet &S, double tol) {
    if (S.class_id() == ClassId::fullspace) {
        return true;
    }
    if (S.class_id() == ClassId::empty_set) {
        return priv_polytope_is_empty(P);
    }
    if (priv_polytope_is_empty(P)) {
        return true;
    }
    if (S.class_id() == ClassId::polytope) {
        return static_cast<const Polytope &>(S).contains(P, "exact", tol);
    }
    return std::nullopt;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::less_equal are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &like,
                      const ContSet &S) {
    check_tol(tol_arg, like.dtype(), "less_equal");
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "less_equal: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("less_equal: it supports a single polytope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Polytope::less_equal(const ContSet &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, is_h_rep() ? A_ : V_, S);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype());
    // 2. the cases that the sets decide
    const std::optional<bool> decided = aux_decided(*this, S, tol);
    // 3. the answer, if there is one
    if (decided) {
        return *decided;
    }
    // 4. an unbounded set is in no bounded set
    if (!priv_polytope_is_bounded(*this)) {
        return false;
    }
    // 5. else by the vertices
    return aux_contains_vertices(S, *this, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
