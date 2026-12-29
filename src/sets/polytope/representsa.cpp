// representsa - whether a polytope is also a set of another type
//
// The set is tested, not converted: the converted set is not returned. "emptySet" is proved by a
// Farkas certificate, "fullspace" decided exactly at the default; the other tests are in
// priv_representsa_by_test, without a proof. A polytope without
// constraints (R^n) or without vertices answers by a table for an empty object (it is a "polytope"
// and an "interval", no "origin", "point" or "parallelotope"; only the one without vertices is a
// "hyperplane", only R^n a "convexSet" and a "levelSet"). Not a batch.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = P.representsa(type);
//           res = P.representsa(type, tol);
//           res = P.is_empty_object();
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           type - the type to compare with:
//             "polytope"       always
//             "convexSet"      always
//             "levelSet"       always
//             "probZonotope"   never
//             "origin"         the set is {0}
//             "point"          the set is one point
//             "emptySet"       the set has no point
//             "fullspace"      the set is R^n
//             "halfspace"      one halfspace
//             "hyperplane"     one equality and no inequality
//             "conHyperplane"  a hyperplane cut by inequalities
//             "interval"       the set is its own box
//             "ellipsoid"      a bounded one-dimensional set, or a point
//             "capsule"        a bounded one-dimensional set
//             "zonotope"       Error::not_supported
//             "parallelotope"  Error::not_supported
//             any other type   whether the set is bounded
//           tol - the tolerance of the tests; optional, default: 0 for "fullspace", else the
//             repository tolerance
//
// Outputs:
//           res - whether the set is a set of that type
//
// See also: Polytope::is_bounded, Polytope::is_full_dim, Polytope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/representsa_.m
// CORA: matrixSet/@matPolytope/isempty.m
// CORA: contSet/@polytope/isemptyobject.m
// CORA: contSet/@contSet/representsa_emptyObject.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_set_type.h"
#include "sets/polytope/private/priv.h"

#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The empty object --------------------------------------------------------------------------------

/// The answer for an empty object, by the table of the empty object.
bool aux_empty_object_answer(const Polytope &P, const std::string &type) {
    // without rows the set is R^n: a polytope, convex set and level set, and no hyperplane
    if (P.is_h_rep() && (type == "hyperplane" || type == "convexSet" || type == "levelSet")) {
        return type != "hyperplane";
    }
    if (type == "polytope" || type == "hyperplane" || type == "interval") {
        return true;
    }
    if (type == "origin" || type == "point" || type == "parallelotope") {
        return false;
    }
    if (type == "fullspace") {
        return P.is_h_rep();
    }
    return P.dim() == 0 || (P.is_v_rep() && P.V().numel() == 0);
}


// Steps -------------------------------------------------------------------------------------------

/// The answer that needs no test of the set: the table of an empty object, and the types that
/// every set answers alike; nothing for the others.
std::optional<bool> aux_clear_answer(const Polytope &P, const std::string &type) {
    if (P.is_empty_object()) {
        return aux_empty_object_answer(P, type);
    }
    if (type == "polytope" || type == "convexSet" || type == "levelSet") {
        return true;
    }
    if (type == "probZonotope") {
        return false;
    }
    return std::nullopt;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::representsa are wrong.
void aux_check_inputs(const Polytope &self, const std::string &type, const Tol &tol_arg,
                      const Tensor &A, const Tensor &V) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value, "'" + type + "' is not a type of set that CORA knows");
    }
    check_tol(tol_arg, (self.is_h_rep() ? A : V).dtype());
    if (!(type != "zonotope" && type != "parallelotope")) {
        CORA_FAIL(Error::not_supported,
                  "the comparison of a polytope with '" + type + "' is not supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Polytope::is_empty_object() const {
    // check inputs
    InputChecks checks;

    // 1. the constraints of the halfspace form and the vertices of the vertex form
    const bool no_rows = !is_h_rep() || (b_.numel() == 0 && be_.numel() == 0);
    const bool no_vertices = !is_v_rep() || V_.numel() == 0;
    return no_rows && no_vertices;
}

bool Polytope::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, type, tol_arg, A_, V_);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype(), *this);
    // 2. an empty object, and the types that every set answers alike
    const std::optional<bool> clear = aux_clear_answer(*this, type);
    // 3. the answer, if there is one
    if (clear) {
        return *clear;
    }
    // 4. the empty set by a Farkas certificate
    if (type == "emptySet") {
        return priv_polytope_is_empty(*this);
    }
    // 5. R^n exactly, unless the caller says else
    if (type == "fullspace") {
        return priv_is_fullspace(*this, tol_arg ? tol : 0.0);
    }
    // 6. the test of the type, without a proof
    return priv_representsa_by_test(*this, type, tol, tol_arg);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
