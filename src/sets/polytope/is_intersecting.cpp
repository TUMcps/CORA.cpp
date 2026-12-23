// is_intersecting - whether a polytope meets a set or points
//
// Method "exact" decides by a linear program: two halfspace sets by the emptiness of their rows, a
// halfspace set and a vertex set by a convex combination, two vertex sets likewise; a constrained
// zonotope (a zonotope and an interval are one) by the least violation of the rows over its points,
// which meets if it is below 1e-6; a bundle by the sum of the slacks. The sets are apart only where
// an exact check of the solver's answer proves it (linprog_certify). Method "approx" says false if
// the set lies beyond a row and can say true for disjoint sets; two polytopes are always decided
// exactly. R^n meets every set that is not empty. A polytope of a single row (one halfspace) is
// decided by the support function of the set along it; several rows, parallel ones too, are not one
// halfspace. In one dimension the interval enclosures decide. Not a batch.
// Without the check (linprog_checked: the default off the lean backend) the sets are apart where
// the solver says so, within its tolerance.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = P.is_intersecting(S);
//           res = P.is_intersecting(S, method);
//           res = P.is_intersecting(S, method, tol);
//           res = P.is_intersecting(I, method, tol);
//           res = P.is_intersecting(Z, method, tol);
//           res = P.is_intersecting(cz, method, tol);
//           res = P.is_intersecting(bundle, method, tol);
//           mask = P.is_intersecting(p, method, tol);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           S - polytope of dimension n
//           I - interval of dimension n
//           Z - zonotope of dimension n
//           cz - constrained zonotope of dimension n
//           bundle - zonotope bundle of dimension n
//           p - points (..., n), one per row
//           method - how the sets are compared (optional):
//             "exact" (default)   a linear program
//             "approx"            a test along the rows of P
//           tol - for points and a single row, as for contains; optional, default: the repository
//             tolerance
//
// Outputs:
//           res - whether the sets have a common point
//           mask - for points, one flag per point (...): whether it lies in P
//
// See also: Polytope::intersect, Polytope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@polytope/isIntersecting_.m
// CORALean: Global/LinProg/Certify/Theorems/CertifySound.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// Linear programs ---------------------------------------------------------------------------------

/// Appends the row (a followed by zeros up to `width`, with a placed at `offset`) to a flat matrix.
void aux_add_row(std::vector<double> &flat, const Row &a, std::size_t offset, std::size_t width) {
    Row row(width, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        row[offset + i] = a[i];
    }
    flat.insert(flat.end(), row.begin(), row.end());
}

/// The factors (the variables from `first` on) in the unit box, the others free. The box goes into
/// the bounds, not into rows: linprog_certify then pays the residual of a factor with its bound,
/// whereas a row leaves it to be repaired to exactly 0, which fails for many generators.
void aux_factor_box(LinProg &lp, std::size_t first) {
    lp.lb.assign(std::size_t(lp.n), -kInf);
    lp.ub.assign(std::size_t(lp.n), kInf);
    std::fill(lp.lb.begin() + std::ptrdiff_t(first), lp.lb.end(), -1.0);
    std::fill(lp.ub.begin() + std::ptrdiff_t(first), lp.ub.end(), 1.0);
}

/// The least violation t of the rows over the points of the constrained zonotope: min t with
/// H x - t <= d, He x = de, x = c + G xi, |xi| <= 1, A xi = b.
bool aux_meets_con_zonotope(const HostH &H, const ConZonotope &cz) {
    // an offset without a point: empty, and linprog_certify takes finite data only
    if (priv_infeasible_offset(H.b, H.be)) {
        return false;
    }
    const HostConZonotope Z = priv_host_con_zonotope(cz);
    const std::size_t n = std::size_t(Z.n), m = std::size_t(Z.m), width = 1 + n + m;
    LinProg lp;
    lp.n = int(width);
    lp.f.assign(width, 0.0);
    lp.f[0] = 1.0;
    for (const Row &a : H.A) {
        Row row = {-1.0};
        row.insert(row.end(), a.begin(), a.end());
        row.resize(width, 0.0);
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
    }
    lp.bineq = H.b;
    for (const Row &a : H.Ae) {
        aux_add_row(lp.Aeq, a, 1, width);
    }
    lp.beq = H.be;
    // x - G xi = c, and the constraints A xi = b of the set
    for (std::size_t i = 0; i < n; ++i) {
        Row row(width, 0.0);
        row[1 + i] = 1.0;
        for (std::size_t j = 0; j < m; ++j) {
            row[1 + n + j] = -Z.G[i * m + j];
        }
        lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
        lp.beq.push_back(Z.c[i]);
    }
    for (int64_t i = 0; i < Z.p; ++i) {
        Row row(width, 0.0);
        for (std::size_t j = 0; j < m; ++j) {
            row[1 + n + j] = Z.A()[std::size_t(i) * m + j];
        }
        lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
        lp.beq.push_back(Z.b()[std::size_t(i)]);
    }
    aux_factor_box(lp, 1 + n);
    // apart only if proved: the set empty, or the least violation at least the threshold
    const LinProgCertificate q = linprog_certify(lp, {lp.f}).front();
    return !q.empty && !(q.lower && *q.lower >= numerics::kPolytopeMeet);
}

/// Whether the polytope meets every zonotope of a bundle: x in P and in each one, with the slacks
/// s >= 0 of the rows summing to zero (the equalities of P count too).
bool aux_meets_bundle(const HostH &H, const ZonoBundle &bundle) {
    // an offset without a point: empty, and linprog_certify takes finite data only
    if (priv_infeasible_offset(H.b, H.be)) {
        return false;
    }
    const std::size_t n = std::size_t(H.n), p = H.A.size();
    std::size_t width = n + p;
    for (const Zonotope &Z : bundle.zonotopes()) {
        width += std::size_t(Z.nr_generators());
    }
    LinProg lp;
    lp.n = int(width);
    lp.f.assign(width, 0.0);
    std::fill(lp.f.begin() + std::ptrdiff_t(n), lp.f.begin() + std::ptrdiff_t(n + p), 1.0);
    for (std::size_t i = 0; i < p; ++i) {
        // A x - s <= d, and the slack is nonnegative
        Row row = H.A[i];
        row.resize(width, 0.0);
        row[n + i] = -1.0;
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(H.b[i]);
    }
    for (const Row &a : H.Ae) {
        aux_add_row(lp.Aeq, a, 0, width);
    }
    lp.beq = H.be;
    std::size_t offset = n + p;
    for (const Zonotope &Z : bundle.zonotopes()) {
        // x - G xi = c for every zonotope
        const std::vector<double> G = Z.generators().matrix_transpose().data(),
                                  c = Z.center().data();
        const std::size_t m = std::size_t(Z.nr_generators());
        for (std::size_t i = 0; i < n; ++i) {
            Row row(width, 0.0);
            row[i] = 1.0;
            for (std::size_t j = 0; j < m; ++j) {
                row[offset + j] = -G[i * m + j];
            }
            lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
            lp.beq.push_back(c[i]);
        }
        offset += m;
    }
    // the slacks nonnegative, the factors in the unit box
    aux_factor_box(lp, n + p);
    std::fill_n(lp.lb.begin() + std::ptrdiff_t(n), p, 0.0);
    // apart only if proved: the set empty, or the least sum of the slacks positive
    const LinProgCertificate q = linprog_certify(lp, {lp.f}).front();
    return !q.empty && !(q.lower && *q.lower > 0.0 && !within_tol(*q.lower, 0.0));
}

/// Whether a point in the convex hull of the vertices V (n, p) satisfies the rows of H: the
/// weights are nonnegative and sum to one.
bool aux_meets_vertices(const HostH &H, const Rows &V) {
    // an offset without a point: empty, and linprog_certify takes finite data only
    if (priv_infeasible_offset(H.b, H.be)) {
        return false;
    }
    const std::size_t n = std::size_t(H.n), p = V.size();
    LinProg lp;
    lp.n = int(n + p);
    lp.f.assign(n + p, 0.0);
    for (const Row &a : H.A) {
        aux_add_row(lp.Aineq, a, 0, n + p);
    }
    lp.bineq = H.b;
    for (std::size_t k = 0; k < p; ++k) {
        Row row(n + p, 0.0);
        row[n + k] = -1.0;
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(0.0);
    }
    for (const Row &a : H.Ae) {
        aux_add_row(lp.Aeq, a, 0, n + p);
    }
    lp.beq = H.be;
    // x = sum of weighted vertices, and the weights sum to one
    for (std::size_t i = 0; i < n; ++i) {
        Row row(n + p, 0.0);
        row[i] = -1.0;
        for (std::size_t k = 0; k < p; ++k) {
            row[n + k] = V[k][i];
        }
        lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
        lp.beq.push_back(0.0);
    }
    Row ones(n + p, 0.0);
    std::fill(ones.begin() + std::ptrdiff_t(n), ones.end(), 1.0);
    lp.Aeq.insert(lp.Aeq.end(), ones.begin(), ones.end());
    lp.beq.push_back(1.0);
    lp.lb.assign(n + p, -kInf);
    // apart only if proved empty (a Farkas certificate)
    return !linprog_certify(lp, {lp.f}).front().empty;
}


// The tests ---------------------------------------------------------------------------------------

/// The least value of a'x over the set (the support function of -a, negated).
double aux_lowest(const ContSet &S, const Row &a, const Tensor &like) {
    Row negated = a;
    for (double &x : negated) {
        x = -x;
    }
    const Tensor value = S.support_function(priv_vector_tensor(like, negated));
    priv_check_points(value);
    return -value.item();
}

/// Whether two polytopes meet, by the forms they hold.
bool aux_meets_polytope(const Polytope &P, const Polytope &S) {
    if (priv_is_fullspace(P) || priv_is_fullspace(S)) {
        return true;
    }
    if (P.is_v_rep() && S.is_v_rep()) {
        return aux_meets_vertices(priv_host_h(S.constraints()), priv_host_points(P.V()));
    }
    if (P.is_h_rep() && S.is_h_rep()) {
        const Polytope::Constraints C1 = P.constraints(), C2 = S.constraints();
        HostH both = priv_host_h(C1);
        const HostH other = priv_host_h(C2);
        both.A.insert(both.A.end(), other.A.begin(), other.A.end());
        both.b.insert(both.b.end(), other.b.begin(), other.b.end());
        both.Ae.insert(both.Ae.end(), other.Ae.begin(), other.Ae.end());
        both.be.insert(both.be.end(), other.be.begin(), other.be.end());
        return !priv_is_empty(both);
    }
    // a halfspace set and a vertex set
    const Polytope &H = P.is_h_rep() && !P.is_v_rep() ? P : S;
    const Polytope &V = &H == &P ? S : P;
    return aux_meets_vertices(priv_host_h(H.constraints()), priv_host_points(V.V()));
}

/// The test of "approx": whether S lies beyond a row of P (false) or not (true).
bool aux_not_beyond(const Polytope &P, const ContSet &S, double tol) {
    const Polytope::Constraints C = P.constraints();
    const HostH H = priv_host_h(C);
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (H.b[i] < aux_lowest(S, H.A[i], C.A)) {
            return false;
        }
    }
    // an equality row needs its offset inside the range of S
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        const double low = aux_lowest(S, H.Ae[i], C.A);
        const double high = S.support_function(priv_vector_tensor(C.A, H.Ae[i])).item();
        if ((H.be[i] < low || H.be[i] > high) && !within_tol(H.be[i], low, tol) &&
            !within_tol(H.be[i], high, tol)) {
            return false;
        }
    }
    return true;
}

/// Whether the polytope is given by exactly one inequality. Rows that are parallel up to a
/// tolerance (representsa "halfspace") are no single row: their offsets belong to normals of other
/// lengths and slightly other directions.
bool aux_is_single_row(const Polytope &P) {
    return P.is_h_rep() && P.b().numel() == 1 && P.be().numel() == 0;
}

/// Whether the halfspace a'x <= b of a single row meets the set: the lowest value of the set along
/// a is within the offset.
bool aux_halfspace_meets(const Polytope &P, const ContSet &S, double tol) {
    const Polytope::Constraints C = P.constraints();
    const HostH H = priv_host_h(C);
    const double bound = aux_lowest(S, H.A[0], C.A);
    return bound <= H.b[0] || within_tol(bound, H.b[0], tol);
}

/// The answer for a set S that is not a polytope and not points, after the checks.
template <class Convert>
bool aux_meets_set(const Polytope &P, const ContSet &S, const std::string &method, double tol,
                   Convert convert) {
    // R^n meets every set that is not empty
    if (priv_is_fullspace(P)) {
        return !S.interval().is_empty();
    }
    if (P.dim() == 1) {
        return P.interval().is_intersecting(S.interval(), tol).all();
    }
    if (aux_is_single_row(P)) {
        return aux_halfspace_meets(P, S, tol);
    }
    if (method == "approx") {
        return aux_not_beyond(P, S, tol);
    }
    return convert(priv_host_h(P.constraints()));
}

/// Raises if a call is refused: the method, a batch, a dimension.
void aux_check_inputs(const Polytope &P, const ContSet &S, const std::string &method) {
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    priv_check_intersecting(method, like, like);
    if (like.ndim() != 2) {
        CORA_FAIL(Error::not_supported, (std::string("a linear program per set: single sets")));
    }
    if (S.dim() != P.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  ("the sets differ in dimension, " + std::to_string(P.dim()) + " and " +
                   std::to_string(S.dim())));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::is_intersecting are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &A, const Tensor &V,
                      const Polytope &S, const std::string &method) {
    check_tol(tol_arg, (self.is_h_rep() ? A : V).dtype());
    aux_check_inputs(self, S, method);
}

/// Raises if the inputs of Polytope::is_intersecting are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &A, const Tensor &V,
                      const ConZonotope &S, const std::string &method) {
    check_tol(tol_arg, (self.is_h_rep() ? A : V).dtype());
    aux_check_inputs(self, S, method);
    // the bounds of "approx" are support functions, which a constrained zonotope does not have yet
    if (!(method == "exact")) {
        CORA_FAIL(Error::not_supported,
                  std::string("'approx' needs the support function of a constrained "
                              "zonotope, which is not ported"));
    }
}

/// Raises if the inputs of Polytope::is_intersecting are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &A, const Tensor &V,
                      const Zonotope &Z, const std::string &method) {
    check_tol(tol_arg, (self.is_h_rep() ? A : V).dtype());
    aux_check_inputs(self, Z, method);
}

/// Raises if the inputs of Polytope::is_intersecting are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &A, const Tensor &V,
                      const Interval &I, const std::string &method) {
    check_tol(tol_arg, (self.is_h_rep() ? A : V).dtype());
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the interval must have column bounds, got the shape " +
                      shape_text(I.inf().shape()));
    }
    // an empty interval meets nothing, and is not checked against the set
    if (!I.is_empty()) {
        aux_check_inputs(self, I, method);
    }
}

/// Raises if the inputs of Polytope::is_intersecting are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &A, const Tensor &V,
                      const ZonoBundle &S, const std::string &method) {
    check_tol(tol_arg, (self.is_h_rep() ? A : V).dtype());
    aux_check_inputs(self, S, method);
}

/// Raises if the inputs of Polytope::is_intersecting are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &like,
                      const std::string &method, const Tensor &p) {
    check_tol(tol_arg, like.dtype());
    if (!(method == "exact" || method == "approx")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'exact' or 'approx', got '" + method + "'");
    }
    if (!(p.defined() && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the points must be (..., " +
                                                 std::to_string(self.dim()) +
                                                 "), one per row, got the shape " +
                                                 (p.defined() ? shape_text(p.shape()) : "()"));
    }
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports single sets, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Polytopes ---------------------------------------------------------------------------------------

bool Polytope::is_intersecting(const Polytope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, A_, V_, S, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype(), *this, S);

    // 2. the whole space meets every set that is not empty
    if (priv_is_fullspace(*this)) {
        return !S.representsa("emptySet", machine_eps());
    }
    // 3. the whole space
    if (priv_is_fullspace(S)) {
        return !representsa("emptySet", machine_eps());
    }
    // 4. in 1D by the interval enclosures
    if (dim() == 1) {
        return interval().is_intersecting(S.interval(), tol).all();
    }
    // 5. a halfspace, given by a single row
    if (aux_is_single_row(*this)) {
        return aux_halfspace_meets(*this, S, tol);
    }
    // 6. else by the program over both
    return aux_meets_polytope(*this, S);
}

// Intervals, zonotopes, constrained zonotopes and bundles -----------------------------------------

bool Polytope::is_intersecting(const ConZonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, A_, V_, S, method);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 2. the tolerance is checked; the exact test needs none
    static_cast<void>(resolve_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype()));

    // 3. R^n meets every set that is not empty; else the program over both
    if (priv_is_fullspace(*this)) {
        return !S.interval().is_empty();
    }
    // 4. the program over both
    return aux_meets_con_zonotope(priv_host_h(constraints()), S);
}

bool Polytope::is_intersecting(const Zonotope &Z, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, A_, V_, Z, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype(), *this, Z);

    // 2. whether they meet
    return aux_meets_set(*this, Z, method, tol,
                         [&](const HostH &H) { return aux_meets_con_zonotope(H, ConZonotope(Z)); });
}

bool Polytope::is_intersecting(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, A_, V_, I, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype(), *this, I);
    // 2. an empty interval meets nothing
    if (I.is_empty()) {
        return false;
    }
    // 3. whether they meet
    return aux_meets_set(*this, I, method, tol,
                         [&](const HostH &H) { return aux_meets_con_zonotope(H, ConZonotope(I)); });
}

bool Polytope::is_intersecting(const ZonoBundle &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, A_, V_, S, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype(), *this, S);

    // 2. whether they meet
    return aux_meets_set(*this, S, method, tol,
                         [&](const HostH &H) { return aux_meets_bundle(H, S); });
}


// Points ------------------------------------------------------------------------------------------

Mask Polytope::is_intersecting(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, is_h_rep() ? A_ : V_, method, p);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype(), *this, p);
    // 2. a point meets the set if it lies in it
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
