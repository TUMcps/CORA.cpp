// representsa - whether a polytope is also a set of another type
//
// The set is tested, not converted: the converted set is not returned. A polytope without
// constraints (R^n) or without vertices answers by a table for an empty object (it is a "polytope"
// and an "interval", no "origin", "point" or "parallelotope"; only the one without vertices is a
// "hyperplane", only R^n a "convexSet" and a "levelSet"). Not a batch.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = P.representsa(type);
//           res = P.representsa(type, tol);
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
//           tol - the tolerance of the tests; optional, default: the repository tolerance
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
// CORA: contSet/@polytope/isemptyobject.m
// CORA: contSet/@contSet/representsa_emptyObject.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_set_type.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// The empty object --------------------------------------------------------------------------------

/// Whether the polytope has no constraint and no vertex in the forms it holds: R^n in halfspace
/// form, or a set without vertices.
bool aux_empty_object(const Polytope &P) {
    const bool no_rows = !P.is_h_rep() || (P.b().numel() == 0 && P.be().numel() == 0);
    const bool no_vertices = !P.is_v_rep() || P.V().numel() == 0;
    return no_rows && no_vertices;
}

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


// Tests of the set --------------------------------------------------------------------------------

/// The support function of the interval (lb, ub) along a, as an Interval gives it.
double aux_box_support(const Tensor &like, const Row &lb, const Row &ub, const Row &a, bool upper) {
    const Interval box(priv_vector_tensor(like, lb), priv_vector_tensor(like, ub));
    Row direction = a;
    if (!upper) {
        for (double &x : direction) {
            x = -x;
        }
    }
    const double value = box.support_function(priv_vector_tensor(like, direction)).item();
    return upper ? value : -value;
}

/// Whether the tight box of the polytope satisfies the rows marked in check: the polytope is then
/// that box. The empty set is an interval.
bool aux_holds_its_box(const Polytope &P, const Rows &rows, const Row &offsets,
                       const std::vector<bool> &check, double tol) {
    if (priv_polytope_is_empty(P)) {
        return true;
    }
    const Interval box = P.interval();
    const Row lb = box.inf().data(), ub = box.sup().data();
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    for (std::size_t c = 0; c < rows.size(); ++c) {
        if (!check[c]) {
            continue;
        }
        const double reach = aux_box_support(like, lb, ub, rows[c], true);
        if (reach > offsets[c] && !within_tol(reach, offsets[c], tol)) {
            return false;
        }
    }
    return true;
}

/// Whether the rows with one nonzero entry bound the set to an interval and the others add nothing
///: a bound of a row is its offset over the norm of the row.
bool aux_is_interval(const Polytope &P, double tol) {
    const HostH H = priv_host_h(P.constraints());
    const std::size_t n = std::size_t(H.n);
    Row lb(n, -kInf), ub(n, kInf);
    auto [rows, offsets] = priv_equality_to_inequality(H);
    std::vector<bool> check(rows.size(), false);
    for (std::size_t c = 0; c < rows.size(); ++c) {
        const Row &a = rows[c];
        if (std::all_of(a.begin(), a.end(), [](double x) { return x == 0.0; })) {
            continue;
        }
        // the single nonzero entry, if there is one, bounds its coordinate
        std::vector<std::size_t> nonzero;
        for (std::size_t i = 0; i < n; ++i) {
            if (!within_tol(a[i], 0.0, tol)) {
                nonzero.push_back(i);
            }
        }
        if (nonzero.size() != 1) {
            check[c] = true;
            continue;
        }
        const std::size_t i = nonzero[0];
        if (a[i] > 0) {
            ub[i] = std::min(offsets[c] / priv_norm(a), ub[i]);
        } else {
            lb[i] = std::max(-offsets[c] / priv_norm(a), lb[i]);
        }
    }
    // a row with several entries must not cut the interval
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    bool cut = false;
    for (std::size_t c = 0; c < rows.size(); ++c) {
        cut = cut || (check[c] && aux_box_support(like, lb, ub, rows[c], true) > offsets[c]);
    }
    // a row that cuts this box may cut off nothing of the polytope (CORA answers false then)
    return !cut || aux_holds_its_box(P, rows, offsets, check, tol);
}

/// Whether the equalities and inequalities together hold a single hyperplane: after normalization
/// the equalities are one.
bool aux_is_con_hyperplane(const Polytope &P, double tol) {
    HostH H = priv_host_h(P.constraints());
    if (H.Ae.size() == 1) {
        return true;
    }
    if (priv_compact_zeros(H, tol)) {
        return false;
    }
    priv_normalize_rows(H);
    priv_snap_opposite_rows(H, tol);
    priv_compact_to_equality(H);
    return H.Ae.size() == 1;
}

/// Whether the set is one halfspace: all its rows are parallel.
bool aux_is_halfspace(const Polytope &P, double tol) {
    if (P.is_v_rep() && !P.is_h_rep()) {
        // in 1D a half-line has its infinite vertices of one sign
        if (P.dim() != 1) {
            return false;
        }
        bool negative = false, positive = false;
        for (const double x : P.V().data()) {
            negative = negative || x == -kInf;
            positive = positive || x == kInf;
        }
        return negative != positive;
    }
    if (P.b().numel() == 1 && P.be().numel() == 0) {
        return true;
    }
    if (P.be().numel() > 0) {
        return false;
    }
    HostH H = priv_host_h(P.constraints());
    priv_compact_zeros(H, tol);
    priv_normalize_rows(H);
    // all pairs of unit rows are equal
    bool parallel = !H.A.empty();
    for (const Row &a : H.A) {
        for (const Row &c : H.A) {
            parallel = parallel && within_tol(priv_dot(a, c), 1.0, tol);
        }
    }
    return parallel;
}

/// Whether the set is a single point: one vertex in 1D, else a set without
/// interior whose affine subspace has dimension zero. The empty set is no point.
bool aux_is_point(const Polytope &P, Tol tol) {
    if (priv_polytope_is_empty(P)) {
        return false;
    }
    if (P.dim() == 1) {
        return priv_polytope_vertices(P).size() == 1;
    }
    const auto [full, subspace] = P.is_full_dim_subspace(tol);
    return !full && subspace.shape().back() == 0;
}

/// Whether the origin is the set: it contains the origin and its interval enclosure is smaller than
/// tol.
bool aux_is_origin(const Polytope &P, double tol) {
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    if (!P.contains(zeros_block(like, P.dim(), 1).squeeze(-1), "exact", tol).all()) {
        return false;
    }
    return P.interval().norm(Tensor::Norm::two).item() <= tol;
}


// Steps -------------------------------------------------------------------------------------------

/// The types that every set answers alike; nothing for the others.
std::optional<bool> aux_same_for_all(const std::string &type) {
    if (type == "polytope" || type == "convexSet" || type == "levelSet") {
        return true;
    }
    if (type == "probZonotope") {
        return false;
    }
    return std::nullopt;
}

/// Whether the polytope represents the type, by the test of that type.
bool aux_by_type(const Polytope &P, const std::string &type, double tol, const Tol &tol_arg) {
    if (type == "origin") {
        return aux_is_origin(P, tol);
    }
    if (type == "point") {
        return aux_is_point(P, tol_arg);
    }
    if (type == "fullspace") {
        return priv_is_fullspace(P, tol);
    }
    if (type == "emptySet") {
        return priv_polytope_is_empty(P);
    }
    if (type == "conHyperplane") {
        return aux_is_con_hyperplane(P, tol);
    }
    if (type == "halfspace") {
        return aux_is_halfspace(P, tol);
    }
    if (type == "interval") {
        return aux_is_interval(P, tol);
    }
    if (type == "hyperplane") {
        return P.is_h_rep() && P.A().shape()[P.A().ndim() - 2] == 0 && P.Ae().shape()[0] == 1;
    }
    if (type == "ellipsoid") {
        return (P.dim() == 1 && P.is_bounded() && !priv_polytope_is_empty(P)) ||
               aux_is_point(P, tol_arg);
    }
    // a capsule is a bounded segment in 1D; the other types are the bounded sets
    if (type == "capsule") {
        return P.dim() == 1 && P.is_bounded();
    }
    return P.is_bounded();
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

bool Polytope::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, type, tol_arg, A_, V_);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype(), *this);
    // 2. an empty object: the table of CORA
    if (aux_empty_object(*this)) {
        return aux_empty_object_answer(*this, type);
    }
    // 3. the types that every set answers alike
    const std::optional<bool> same = aux_same_for_all(type);
    // 4. the answer, if there is one
    if (same) {
        return *same;
    }
    // 5. the test of the type
    return aux_by_type(*this, type, tol, tol_arg);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
