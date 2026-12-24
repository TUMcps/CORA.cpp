// contains - whether a zonotope contains a zonotope, an interval, points or matrices
//
// Without a tolerance a true is a proof, decided exactly (priv_contains_facets): if every generator
// of Z lies on one axis, by rows; else for "exact:polymax", and for "exact" below dimension 4, by
// the facet normals of Z. A zonotope that is not full-dimensional and no box holds nothing there.
// A given tol, "exact:venum", "exact" from dimension 4 on and "approx" (the sufficient test [1])
// are decided in rounded arithmetic by priv_contains_rounded, outside the proof. Not for a batch.
// A NaN, or an infinite entry other than the end of an interval, is Error::reach_set_explosion.
// A point is held by the exact tests in the same cases; else, and with a given tol, if its norm
// relative to the center is at most 1 + tol, by certificates and a linear program. A matrix
// zonotope holds the matrices of its shape as the stacked points.
//
// Syntax:
//           res = Z.contains(p);
//           res = Z.contains(p, method);
//           res = Z.contains(p, method, tol);
//           res = Z.contains(S, method, tol);
//           res = Z.contains(I, method, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           S - a zonotope of dimension n
//           I - an interval of dimension n
//           p - points (..., n), one per row; for a matrix zonotope (r, c) or (N, r, c)
//           method - how containment is decided (optional):
//             "exact" (default)    exact
//             "exact:venum"        exact, by the vertices of S
//             "exact:polymax"      exact, by the support values of S along the facets of Z
//             "approx"             sufficient, up to tol: false does not say that S is not in Z [1]
//             "approx:st"          as "approx"
//             "approx:stDual"      Error::not_supported
//             "sampling"           Error::not_supported
//             "sampling:primal"    Error::not_supported
//             "sampling:dual"      Error::not_supported
//             "opt"                Error::not_supported
//           tol - how far a set may lie outside, and how flat Z may be; optional, default 0: a true
//             is then a proof on the exact routes
//
// Outputs:
//           res - whether S or I lies in Z
//           mask - one flag per point (...), of the shape of p without its last axis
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

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m
// CORA: matrixSet/@matZonotope/contains.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "global/scalar_interval.h"
#include "global/tensor/derived.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/zonotope/private/priv.h"
#include "sets/zonotope/private/priv_stacking.h"
#include <utility>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope that contains the bounded interval I: its radius rounded up to reach both ends.
HostZonotope aux_around(const Interval &I) {
    const std::vector<double> c = I.center().data(), lo = I.inf().data(), hi = I.sup().data();
    std::vector<std::size_t> axes;
    std::vector<double> radius;
    for (std::size_t i = 0; i < c.size(); ++i) {
        const double r =
            std::max(cora::detail::sub_up(hi[i], c[i]), cora::detail::sub_up(c[i], lo[i]));
        if (r > 0) {
            axes.push_back(i);
            radius.push_back(r);
        }
    }
    HostZonotope Z{int64_t(c.size()), int64_t(axes.size()), c, {}};
    Z.G.assign(c.size() * axes.size(), 0.0);
    for (std::size_t j = 0; j < axes.size(); ++j) {
        Z.G[axes[j] * axes.size() + j] = radius[j];
    }
    return Z;
}


// Methods -----------------------------------------------------------------------------------------

/// The route of a method for sets; raises for one that is not known or not supported.
ContainsRoute aux_route(const std::string &method) {
    const bool absent = method == "approx:stDual" || method == "opt" || method == "sampling" ||
                        method == "sampling:primal" || method == "sampling:dual";
    if (absent) {
        CORA_FAIL(Error::not_supported, "the method '" + method + "' is not supported");
    }
    if (method == "exact") {
        return ContainsRoute::exact;
    }
    if (method == "exact:venum") {
        return ContainsRoute::venum;
    }
    if (method == "exact:polymax") {
        return ContainsRoute::polymax;
    }
    if (method != "approx" && method != "approx:st") {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
    }
    return ContainsRoute::approx;
}

/// Whether the exact test takes the facets: polymax on request, and below dimension 4.
bool aux_by_facets(ContainsRoute route, int64_t n) {
    return route == ContainsRoute::polymax || (route == ContainsRoute::exact && n < 4);
}


// Sets --------------------------------------------------------------------------------------------

/// Whether the zonotope contains the zonotope S: at tol 0 by an exact test, where there is one.
bool aux_contains_zonotope(const Zonotope &Z, const Zonotope &S, ContainsRoute route, double tol) {
    if (tol == 0) {
        const std::optional<std::vector<double>> exact = priv_contains_exactly(
            Z, {priv_host_zonotope(S.compact("zeros", 0.0))}, aux_by_facets(route, Z.dim()));
        if (exact) {
            return (*exact)[0] != 0;
        }
    }
    return priv_contains_set_rounded(Z, S, route, tol);
}


// Points and matrices -----------------------------------------------------------------------------

/// The points (n, N) as zonotopes without generators.
std::vector<HostZonotope> aux_host_points(const Tensor &p) {
    const std::vector<double> x = p.data();
    const int64_t n = p.shape()[0], N = p.shape()[1];
    std::vector<HostZonotope> points;
    for (int64_t k = 0; k < N; ++k) {
        HostZonotope point{n, 0, {}, {}};
        for (int64_t i = 0; i < n; ++i) {
            point.c.push_back(x[std::size_t(i * N + k)]);
        }
        points.push_back(std::move(point));
    }
    return points;
}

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


/// Points (..., n) in the vector zonotope Z, one flag each: at tol 0 by an exact test where there
/// is one, else by certificates and the program.
Mask aux_contains_points(const Zonotope &Z, const Tensor &p, const std::string &method,
                         double tol) {
    // the flags have the batch shape: the shape of the rows without their entries
    Shape batch = p.shape();
    batch.pop_back();
    const Tensor columns = p.reshape({p.numel() / Z.dim(), Z.dim()}).matrix_transpose();
    const std::optional<std::vector<double>> exact =
        tol == 0 ? priv_contains_exactly(Z, aux_host_points(columns),
                                         aux_by_facets(aux_route(method), Z.dim()))
                 : std::nullopt;
    const std::vector<double> flags =
        exact ? *exact : priv_contains_points_rounded(Z, columns, tol);
    return Mask(Tensor::like(Z.center(), flags, batch));
}

/// Whether the zonotope contains the interval I: at tol 0 by an exact test of a zonotope around I,
/// where there is one; else the interval as the zonotope of its axes.
bool aux_contains_interval(const Zonotope &Z, const Interval &I, const std::string &method,
                           double tol) {
    // a zonotope is bounded, an interval with an infinite end is not
    if (!priv_all_finite(I.inf()) || !priv_all_finite(I.sup())) {
        return false;
    }
    const ContainsRoute route = aux_route(method);
    if (tol == 0) {
        const std::optional<std::vector<double>> exact =
            priv_contains_exactly(Z, {aux_around(I)}, aux_by_facets(route, Z.dim()));
        if (exact) {
            return (*exact)[0] != 0;
        }
    }
    return priv_contains_set_rounded(Z, I.zonotope(), route, tol);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for a batch, or for a method that is not known or not supported.
void aux_check_method(bool batch, const std::string &method) {
    if (batch) {
        CORA_FAIL(Error::not_supported, "a linear program per set: it supports a single "
                                        "zonotope, not a batch");
    }
    aux_route(method);
}

/// Raises if the inputs of Zonotope::contains are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Zonotope &S,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    // the dimensions, then the batch and the method
    priv_check_zonotopes(self, S);
    aux_check_method(c.ndim() != 1 || S.center().ndim() != 1, method);
}

/// Raises if the inputs of Zonotope::contains are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Interval &I,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    priv_check_box(self, I, "contains");
    aux_check_method(c.ndim() != 1 || I.inf().ndim() != 1, method);
}

/// Raises if the zonotope or a point is not finite: a comparison with NaN would answer something.
void aux_check_finite(const Zonotope &Z, const Tensor &p) {
    priv_check_finite(Z);
    if (!priv_all_finite(p)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the points have NaN or infinite entries, so no test on them has an answer");
    }
}

/// Raises for a batch, or for a method that points do not have.
void aux_check_point_method(bool batch, const std::string &method) {
    aux_check_method(batch, method);
    if (method == "approx:st") {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
    }
}

/// Raises if the points or the method of Zonotope::contains are wrong for the zonotope.
void aux_check_inputs(const Zonotope &self, const Tensor &p, const std::string &method,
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
    aux_check_point_method(c.ndim() != 1, method);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, S, method);
    }

    // 1. operands of one backend, device and dtype, also from within an operation
    priv_check_places(*this, S);
    // 2. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(S);
    // 3. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 4. containment
    return aux_contains_zonotope(*this, S, aux_route(method), tol);
}

bool Zonotope::contains(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, I, method);
    }

    // 1. operands of one backend, device and dtype, also from within an operation
    priv_check_places(*this, I);
    // 2. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(I);
    // 3. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 4. containment
    return aux_contains_interval(*this, I, method, tol);
}

Mask Zonotope::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p, method, tol_arg);
    }

    // 1. operands of one backend, device and dtype, also from within an operation
    cora::detail::check_pair(c_, p);
    // 2. a NaN or an infinite entry has no answer
    aux_check_finite(*this, p);
    // 3. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 4. matrices in a matrix zonotope: one set, matrices of its shape
    if (elem_rank_ == 2) {
        return aux_contains_matrices(*this, p, method, tol);
    }
    // 5. points of a vector zonotope
    return aux_contains_points(*this, p, method, tol);
}

Mask Zonotope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
