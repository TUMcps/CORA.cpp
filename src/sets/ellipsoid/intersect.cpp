// intersect - the intersection of an ellipsoid with a point, an ellipsoid or a polytope
//
// The ellipsoids are single, not batched. A point is contained up to the machine epsilon. The
// intersection with an ellipsoid that is a point is that point or empty, the same for either
// operand; the empty ellipsoid is the result when one operand is empty. Two ellipsoids that are no
// points give the ellipsoid of the family of Kurzhanski and Varaiya of least volume that contains
// the intersection ("outer"), or the one of greatest volume inside it ("inner", a semidefinite
// program). A list is cut one after the other ("outer"), or gives one inner ellipsoid of all. A
// hyperplane cuts an ellipsoid exactly; a polytope one halfspace at a time.
//
// Syntax:
//           R = E.intersect(p);
//           R = E.intersect(S);
//           R = E.intersect(S, method);
//           R = E.intersect(P, method);
//           R = E.intersect(list, method);
//
// Inputs:
//           E - ellipsoid of dimension n, not a batch
//           p - point (n)
//           S - ellipsoid of dimension n
//           P - polytope of dimension n (a hyperplane or with halfspaces)
//           list - ellipsoids of dimension n
//           method - which approximation of the intersection is asked for (optional):
//             "outer" (default)   an ellipsoid that contains the intersection
//             "inner"             an ellipsoid inside it; ellipsoids that only touch in a point
//                                 are Error::solver_issue
//
// Outputs:
//           R - the point as an ellipsoid (Q = 0) if the ellipsoid contains it, else the empty
//             ellipsoid; else the approximation of the intersection
//
// Guarantee: outer
//
// See also: contains, Zonotope::intersect
//
// References:
//    [1] A. Kurzhanski et al. "Ellipsoidal Toolbox manual", EECS Technical Report
//        UCB/EECS-2006-46, 2006.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/and_.m
// CORA: contSet/@ellipsoid/private/priv_andHyperplane.m
// CORA: contSet/@ellipsoid/private/priv_andPolytope.m
// CORA: contSet/@ellipsoid/private/priv_andEllipsoidOA.m
// CORA: contSet/@ellipsoid/private/priv_rootfnc.m
// CORA: contSet/@ellipsoid/private/priv_compIntersectionParam.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/ellipsoid/private/priv_meet_held.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The point p as the result of an intersection that holds it: Q = 0 around p.
Ellipsoid aux_point(const Ellipsoid &like, const Tensor &p) {
    const int64_t n = like.dim();
    return {p, like.Q().zeros_like({n, n})};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::intersect are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &p) {
    if (!(p.defined() && is_vector(p, self.dim()) && p.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the point must be a vector (" + std::to_string(self.dim()) + ")");
    }
    priv_check_unbatched(self);
}

/// Raises if the inputs of Ellipsoid::intersect are wrong.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &S, const std::string &method) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the ellipsoids differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'outer' or 'inner', got '" + method + "'");
    }
    priv_check_unbatched(self);
    priv_check_unbatched(S);
}

/// Raises if the inputs of Ellipsoid::intersect with a polytope are wrong.
void aux_check_inputs(const Ellipsoid &self, const Polytope &P, const std::string &method) {
    if (!(P.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the polytope has dimension " +
                                                 std::to_string(P.dim()) + ", the ellipsoid " +
                                                 std::to_string(self.dim()));
    }
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'outer' or 'inner', got '" + method + "'");
    }
    priv_check_unbatched(self);
}


// Polytopes ---------------------------------------------------------------------------------------

/// The ellipsoid cut by the rows of A x <= b one after the other, then by the hyperplanes Ae x =
/// be; the rows are scaled to unit normals. Empty as soon as one cut is empty.
Ellipsoid aux_cut_rows(Ellipsoid E, const Polytope::Constraints &c, const std::string &method) {
    const auto unit = [](const Tensor &A, const Tensor &b, int64_t i) {
        const Tensor row = A.slice(0, i, i + 1).reshape({A.shape()[1]});
        const double length = row.vector_norm(Tensor::Norm::two, -1).item();
        return std::pair<Tensor, double>(row / length, b.slice(0, i, i + 1).item() / length);
    };
    for (int64_t i = 0; i < c.A.shape()[0] && !priv_is_empty(E); ++i) {
        const auto [a, beta] = unit(c.A, c.b, i);
        const Ellipsoid cut = priv_and_halfspace(E, a, beta, method);
        // checked: an outer one is proved to hold what the row leaves
        E = method == "outer" ? priv_proved_meet(cut, {E},
                                                 {priv_meet_cut(E, c.A.slice(0, i, i + 1).data(),
                                                                c.b.slice(0, i, i + 1).item())})
                              : cut;
    }
    for (int64_t i = 0; i < c.Ae.shape()[0] && !priv_is_empty(E); ++i) {
        const auto [a, beta] = unit(c.Ae, c.be, i);
        E = priv_and_hyperplane(E, a, beta);
    }
    return E;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::intersect(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. the machine epsilon is the tolerance of this test
    if (contains(p, "exact", machine_eps(Q_.dtype())).all()) {
        return aux_point(*this, p);
    }
    // 2. empty
    return empty(dim());
}

Ellipsoid Ellipsoid::intersect(const Ellipsoid &S, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, method);
    }

    // 1. an empty operand
    if (priv_is_empty(*this) || priv_is_empty(S)) {
        return empty(dim());
    }
    // 2. eps
    const double eps = machine_eps(Q_.dtype());
    // 3. a point intersects an ellipsoid in itself or in nothing
    if (priv_is_point(*this)) {
        return S.contains(q_, "exact", eps).all() ? aux_point(*this, q_) : empty(dim());
    }
    // 4. a point
    if (priv_is_point(S)) {
        return contains(S.q(), "exact", eps).all() ? aux_point(S, S.q()) : empty(dim());
    }
    // 5. inner: of greatest volume; outer: the least of the family, checked: proved to hold it
    return method == "inner" ? priv_and_ellipsoid_ia({*this, S})
                             : priv_proved_meet(priv_and_ellipsoid_oa(*this, S), {*this, S}, {});
}

Ellipsoid Ellipsoid::intersect(const std::vector<Ellipsoid> &list,
                               const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        for (const Ellipsoid &S : list) {
            aux_check_inputs(*this, S, method);
        }
    }

    // 1. all ellipsoids
    std::vector<Ellipsoid> all = {*this};
    all.insert(all.end(), list.begin(), list.end());
    // 2. inner: one program for all
    if (method == "inner") {
        return priv_and_ellipsoid_ia(all);
    }
    // 3. outer: one after the other
    Ellipsoid E = *this;
    // 4. each cuts the last
    for (const Ellipsoid &S : list) {
        E = E.intersect(S, method);
    }
    // 5. what is left
    return E;
}

Ellipsoid Ellipsoid::intersect(const Polytope &P, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P, method);
    }

    // 1. an empty operand
    if (priv_is_empty(*this) || P.representsa("emptySet")) {
        return empty(dim());
    }
    // 2. a point: itself if the polytope holds it
    if (priv_is_point(*this)) {
        return P.contains(q_, "exact", machine_eps(Q_.dtype())).all() ? aux_point(*this, q_)
                                                                      : empty(dim());
    }
    // 3. one cut per halfspace and per hyperplane
    return aux_cut_rows(*this, P.constraints(), method);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
