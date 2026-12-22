// contains - whether a zonotope contains points, a zonotope or an interval
//
// Exact containment of a point is the norm of the point relative to the center at most 1 + tol,
// a linear program; only the points that a certificate does not settle (inside or outside by a
// margin of 1e-6, priv_contains_points) go to it. For a set it searches the vertices
// ("exact:venum") or compares support values along the facet normals of Z ("exact:polymax"), and
// "exact" picks polymax below dimension 4. A zonotope that is not full-dimensional is enlarged by
// tol. Not for a batch.
//
// "approx" (for sets) is the sufficient test [1], a linear program. Checked (linprog_checked: by
// default on lean), true comes only with a proof (priv_contains_zonotope), without tol: a set
// that touches the boundary, and any set in a flat Z, has none. Unchecked, S lies in Z scaled by at
// most 1 + tol, tol relative to the size of the sets. A NaN, or an infinite entry other than the
// end of an interval, is Error::reach_set_explosion.
//
// Syntax:
//           mask = Z.contains(p);
//           mask = Z.contains(p, method);
//           mask = Z.contains(p, method, tol);
//           res = Z.contains(S, method, tol);
//           res = Z.contains(I, method, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           p - points (..., n), one per row
//           S - a zonotope of dimension n
//           I - an interval of dimension n
//           method - how containment is decided (optional):
//             "exact" (default)    exact
//             "exact:venum"        exact, by the vertices of S
//             "exact:polymax"      exact, by the support values of S along the facets of Z
//             "approx"             sufficient: true is proved if checked (above), else up to tol;
//               false proves nothing [1]; for points as "exact"
//             "approx:st"          as "approx", for sets only
//             "approx:stDual"      Error::not_supported
//             "sampling"           Error::not_supported
//             "sampling:primal"    Error::not_supported
//             "sampling:dual"      Error::not_supported
//             "opt"                Error::not_supported
//           tol - how far a point may lie outside, and how flat Z may be; not used by a checked
//             "approx" for sets; optional, default: the repository tolerance (docs/architecture.md)
//
// Outputs:
//           mask - one flag per point (...), of the shape of p without its last axis
//           res - whether S or I lies in Z
//
// See also: boundary_point, Interval::contains
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] A. Kulmburg, M. Althoff. "On the co-NP-completeness of the zonotope containment problem",
//        European Journal of Control, 2021.
//    [3] A. Kulmburg, L. Schaefer, M. Althoff. "Approximability of the containment problem for
//        zonotopes and ellipsotopes", IEEE TAC, 2025.
//    [4] A. Kulmburg, I. Brkan, M. Althoff. "Search-based and stochastic solutions to the zonotope
//        and ellipsotope containment problems", ECC 2024.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m
// CORA: matrixSet/@matZonotope/contains.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/zonotope/private/priv.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The zonotope without the generators that are zero up to tol, or up to the default tolerance if
/// that is smaller.
Zonotope aux_compact(const Zonotope &Z, double tol) {
    return Z.compact("zeros", std::min(tol, default_tol(Z.center().dtype())));
}

/// The zonotope as the containment tests need it: without zero generators, and enlarged by tol if
/// it is not full-dimensional.
Zonotope aux_prepared(const Zonotope &Z, double tol) {
    const Zonotope compacted = aux_compact(Z, tol);
    const int64_t m = compacted.nr_generators();
    if (m > 0 && compacted.generators().matrix_rank(tol) == Z.dim()) {
        return compacted;
    }
    const Tensor &c = compacted.center();
    const Tensor r = c.full_like(c.shape(), tol);
    return compacted.plus(Interval(r.negative(), r));
}

/// Generators of the size one up to this factor stay for the exact methods: beyond it, the products
/// of a facet normal or a singular value could overflow or vanish.
constexpr double kKeepSize = 0x1p64;

/// The power of two that brings the largest generator entry of the sets to the size one, if it is
/// outside [1 / keep, keep]; else 1. Sets, points and tol times this number give the same answer.
double aux_size_factor(const Zonotope &Z, const Zonotope &S, double keep = kKeepSize) {
    double largest = 0;
    for (const Zonotope *set : {&Z, &S}) {
        for (const double g : set->generators().detach().data()) {
            largest = std::max(largest, std::abs(g));
        }
    }
    if (!(largest > 0) || !std::isfinite(largest) || (largest <= keep && largest >= 1.0 / keep)) {
        return 1.0;
    }
    const double factor = std::ldexp(1.0, std::min(1023, -std::ilogb(largest)));
    // the centers must not overflow, nor lose digits
    for (const Zonotope *set : {&Z, &S}) {
        for (const double c : set->center().detach().data()) {
            if (!std::isfinite(c * factor) || (c * factor) / factor != c) {
                return 1.0;
            }
        }
    }
    return factor;
}

/// Whether the zonotope contains each point of the matrix p (n, N), as flags; `exact` picks the
/// program.
std::vector<double> aux_contains_matrix(const Zonotope &Z, const Tensor &p, double tol) {
    const int64_t N = p.shape().back();
    const Zonotope compacted = aux_compact(Z, tol);
    std::vector<double> flags(N, 1.0);
    if (compacted.nr_generators() == 0) { // a point
        const std::vector<double> c = compacted.center().data(), x = p.data();
        for (int64_t i = 0; i < Z.dim(); ++i) {
            for (int64_t k = 0; k < N; ++k) {
                if (!within_tol(x[i * N + k], c[i], tol)) {
                    flags[k] = 0.0;
                }
            }
        }
        return flags;
    }
    if (priv_is_box(compacted, tol)) { // a box: every point by its bounds
        const Interval box = compacted.interval();
        for (int64_t k = 0; k < N; ++k) {
            if (!box.contains(p.slice(-1, k, k + 1).squeeze(-1), tol).all()) {
                flags[k] = 0.0;
            }
        }
        return flags;
    }
    return priv_contains_points(aux_prepared(Z, tol), p, tol);
}


// Sets --------------------------------------------------------------------------------------------

/// Whether the support of S along each halfspace C x <= d of Z is at most d: one matrix product,
/// fast for many generators in low dimension.
bool aux_contains_polymax(const Zonotope &Z, const Zonotope &S, double tol) {
    const auto [C, d] = priv_zonotope_halfspaces(Z);
    // layout: the product with columns
    const Tensor support = C.matmul(S.center().expand_dims(-1)) +
                           C.matmul(S.generators().matrix_transpose()).abs_sum();
    const std::vector<double> b = d.data(), b_ = support.data();
    for (size_t i = 0; i < b.size(); ++i) {
        if (b_[i] > b[i] && !within_tol(b[i], b_[i], tol)) {
            return false;
        }
    }
    return true;
}

/// Whether the zonotope contains the zonotope S by the method.
bool aux_contains_zonotope(const Zonotope &Z, const Zonotope &S, const std::string &method,
                           double tol) {
    // 1. checked, the sufficient test is true only by a witness: no shortcut comes before it
    const bool approx = method == "approx" || method == "approx:st";
    if (approx && linprog_checked()) {
        return priv_containment_sadraddini_tedrake(priv_host_zonotope(S), priv_host_zonotope(Z));
    }
    // 2. sets of the size one: for the solver always, with a tolerance relative to it
    const double k = aux_size_factor(Z, S, approx ? 1.0 : kKeepSize);
    if (k != 1.0) {
        return aux_contains_zonotope(Z * k, S * k, method, approx ? tol : tol * k);
    }
    const Zonotope inner = aux_compact(S, tol);
    // 3. a point, a point Z, a box
    if (inner.nr_generators() == 0) {
        return aux_contains_matrix(Z, inner.center().expand_dims(-1), tol)[0] != 0.0;
    }
    const Zonotope compacted = aux_compact(Z, tol);
    if (compacted.nr_generators() == 0) {
        return false; // a point holds no set
    }
    if (priv_is_box(compacted, tol)) { // a box holds S iff it holds the interval enclosure of S
        const Interval box = compacted.interval(), around = inner.interval();
        return box.contains(around.inf(), tol).all() && box.contains(around.sup(), tol).all();
    }
    // 4. the sufficient test, the solver's word
    const Zonotope outer = aux_prepared(Z, tol);
    if (approx) {
        return priv_containment_scaling(priv_host_zonotope(inner), priv_host_zonotope(outer)) <=
               1 + tol;
    }
    // 5. the exact methods: "exact" is the vertex search from dimension 4 on
    const bool polymax = method == "exact:polymax" || (method == "exact" && Z.dim() < 4);
    if (polymax) {
        return aux_contains_polymax(outer, inner, tol);
    }
    return priv_containment_vertex_enumeration(priv_host_zonotope(inner), priv_host_zonotope(outer),
                                               tol);
}

/// Raises if the call is refused: a batch, a method not known for the operand (points or a
/// set) or not supported.
void aux_check_inputs(bool batch, const std::string &method, bool points) {
    if (batch) {
        CORA_FAIL(Error::not_supported, "a linear program per set: it supports a single "
                                        "zonotope, not a batch");
    }
    const bool for_sets = method == "approx:st" || method == "approx:stDual" ||
                          method == "sampling" || method == "sampling:primal" ||
                          method == "sampling:dual" || method == "opt";
    const bool known = method == "exact" || method == "exact:venum" || method == "exact:polymax" ||
                       method == "approx" || (!points && for_sets);
    if (!known) {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
    }
    if (method == "approx:stDual" || method == "opt" || method.rfind("sampling", 0) == 0) {
        CORA_FAIL(Error::not_supported, "the method '" + method + "' is not supported");
    }
}


// Matrices ----------------------------------------------------------------------------------------

/// Whether the matrices M (rows, cols) or (p, rows, cols) are in the matrix zonotope Z: their
/// stacked columns in the stacked zonotope, type "exact" or "approx". One flag per matrix, a 0-d
/// mask for one matrix.
Mask aux_contains_matrices(const Zonotope &Z, const Tensor &M, const std::string &type,
                           double tol) {
    // the points are the stacked matrices, one per row
    const Tensor matrices = M.ndim() == 2 ? M.expand_dims(0) : M;
    const Tensor points = priv_stack_columns(matrices).squeeze(-1);
    const Mask flags = Z.stacked().contains(points, type, tol);
    return M.ndim() == 2 ? Mask(flags.tensor().reshape(Shape{})) : flags;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the zonotope or a point is not finite: a comparison with NaN would answer something.
void aux_check_finite(const Zonotope &Z, const Tensor &p) {
    priv_check_finite(Z);
    if (!priv_all_finite(p)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the points have NaN or infinite entries, so no test on them has an answer");
    }
}

/// Raises if the inputs of Zonotope::contains are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Zonotope &S,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    // the dimensions, then the batch and the method
    priv_check_zonotopes(self, S);
    aux_check_inputs(c.ndim() != 1 || S.center().ndim() != 1, method, false);
}

/// Raises if the inputs of Zonotope::contains are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Interval &I,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    priv_check_box(self, I, "contains");
    aux_check_inputs(c.ndim() != 1 || I.inf().ndim() != 1, method, false);
}

/// Raises if the points or the method of Zonotope::contains are wrong for the zonotope.
void aux_check_points(const Zonotope &self, const Tensor &p, const std::string &method,
                      const Tol &tol_arg) {
    const Tensor &c = self.center();
    check_tol(tol_arg, c.dtype());
    if (self.elem_rank() == 2) {
        if (!(method == "exact" || method == "approx")) {
            CORA_FAIL(Error::wrong_value,
                      "the type must be 'exact' or 'approx', got '" + method + "'");
        }
        if (!(c.ndim() == 2)) {
            CORA_FAIL(Error::not_supported, std::string("not supported for a batch of sets"));
        }

        // matrices of the shape of the set, one or a list
        const int64_t rows = c.size(-2), cols = c.size(-1);
        if (!((p.ndim() == 2 || p.ndim() == 3) && p.numel() > 0 && p.size(-2) == rows &&
              p.size(-1) == cols)) {
            CORA_FAIL(Error::dimension_mismatch, "the matrices must be (" + std::to_string(rows) +
                                                     ", " + std::to_string(cols) +
                                                     ") or (p, rows, cols), got the shape " +
                                                     shape_text(p.shape()));
        }
        return;
    }
    if (!is_vector(p, self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points must be (..., " + std::to_string(self.dim()) +
                      "), one per row, got the shape " + shape_text(p.shape()));
    }
    aux_check_inputs(c.ndim() != 1, method, true);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Zonotope::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_points(*this, p, method, tol_arg);
    }

    // 1. a NaN or an infinite entry has no answer
    aux_check_finite(*this, p);
    // 2. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 3. matrices in a matrix zonotope: one set, matrices of its shape
    if (elem_rank_ == 2) {
        return aux_contains_matrices(*this, p, method, tol);
    }
    // 4. points of a vector zonotope: rows (..., n), the batch shape of the flags
    Shape batch = p.shape();
    // 5. the point rows without their entries
    batch.pop_back();
    // 6. flags: the points tested as columns (n, N), in the size one if the set is of another size
    const double k = aux_size_factor(*this, *this);
    const Tensor columns = p.reshape({p.numel() / dim(), dim()}).matrix_transpose();
    const std::vector<double> flags = k == 1.0
                                          ? aux_contains_matrix(*this, columns, tol)
                                          : aux_contains_matrix(*this * k, columns * k, tol * k);
    // 7. mask
    return Mask(Tensor::like(c_, flags, batch));
}

bool Zonotope::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, S, method);
    }

    // 1. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(S);
    // 2. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 3. containment
    return aux_contains_zonotope(*this, S, method, tol);
}

bool Zonotope::contains(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, I, method);
    }

    // 1. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(I);
    // 2. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 3. a zonotope is bounded, an interval with an infinite end is not
    if (!priv_all_finite(I.inf()) || !priv_all_finite(I.sup())) {
        return false;
    }
    // 4. an interval is the zonotope of its axes; checked, one that encloses it
    const Zonotope S = linprog_checked() && !I.is_empty() ? priv_zonotope_around(I) : I.zonotope();
    return aux_contains_zonotope(*this, S, method, tol);
}

Mask Zonotope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
