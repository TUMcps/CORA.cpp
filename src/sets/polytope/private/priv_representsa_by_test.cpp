// priv_representsa_by_test - the types of sets a polytope is tested for without a proof
//
// Structural tests up to tol, on rows that are normalized with rounding, and on the box of the set
// along its rows: "interval", "conHyperplane", "halfspace", "hyperplane", "point", "origin" and the
// types that only a bounded set or a set of one dimension is. No true here is a proof; "emptySet"
// and "fullspace" are in representsa.
//
// Syntax:
//           res = priv_representsa_by_test(P, type, tol, tol_arg);
//
// Inputs:
//           P - a polytope with at least one row or vertex
//           type - any string: the class of sets to test for, checked by representsa
//           tol - what counts as zero
//           tol_arg - the same as given by the caller, for the tests of the dimension
//
// Outputs:
//           res - true if the polytope passes the test of the type
//
// See also: Polytope::representsa

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Adrian Kulmburg, Mark Wetzlinger
// CORA: contSet/@polytope/representsa_.m
// CORA.cpp: coracpp/polytope/representsa_by_test

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "sets/cont_set/private/priv_set_type.h"
#include "sets/polytope/private/priv.h"
#include <optional>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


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


// Types of rows -----------------------------------------------------------------------------------

/// Whether the equalities and inequalities together hold a single hyperplane: after normalization
/// the equalities are one.
bool aux_is_con_hyperplane(const Polytope &P, double tol) {
    HostH H = priv_host_h(P.constraints());
    // one equality that is a hyperplane: 0'x = 0 is all of R^n, and 0'x = b no point
    if (H.Ae.size() == 1 &&
        std::any_of(H.Ae[0].begin(), H.Ae[0].end(), [](double a) { return a != 0; })) {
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


// Dispatch ----------------------------------------------------------------------------------------

/// The types that the rows and the box of the polytope decide; nothing for the others.
std::optional<bool> aux_by_rows(const Polytope &P, const std::string &type, double tol) {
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
    return std::nullopt;
}

/// The other types, by the set itself: the origin, a point, and the sets that a bounded polytope or
/// one of dimension one is.
bool aux_by_set(const Polytope &P, const std::string &type, double tol, const Tol &tol_arg) {
    if (!priv_is_set_type(type)) {
        CORA_FAIL(Error::wrong_value, "'" + type + "' is not a type of set that CORA knows");
    }
    if (type == "origin") {
        return aux_is_origin(P, tol);
    }
    if (type == "point") {
        return aux_is_point(P, tol_arg);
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

} // namespace


// ===========================================  MAIN  =========================================== //

/// Whether the polytope represents the type, by the test of that type.
bool priv_representsa_by_test(const Polytope &P, const std::string &type, double tol,
                              const Tol &tol_arg) {
    // 1. the types read off the rows
    const std::optional<bool> rows = aux_by_rows(P, type, tol);
    // 2. the answer, if the rows gave one
    if (rows) {
        return *rows;
    }
    // 3. else by the set itself
    return aux_by_set(P, type, tol, tol_arg);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
