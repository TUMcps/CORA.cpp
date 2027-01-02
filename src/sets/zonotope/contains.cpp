// contains - whether a zonotope contains a zonotope, an interval, an ellipsoid, points or matrices
//
// Without a tolerance a true of the exact tests is a proof (priv_contains_facets): by rows if every
// generator lies on one axis, else by the facet normals for "exact:polymax" and for "exact" below
// 4 dimensions. A given tol (a distance in the max norm), "exact:venum", "exact" from dimension 4
// on and "approx" [1] are decided in rounded arithmetic (priv_contains_rounded), outside the proof.
// A point is held by the exact tests in the same cases, else by certificates and a linear program;
// a boundary point of many facets can then read as outside. "sampling*" and "opt" search for a
// counterexample [3,4]: a false is certain, a true is no proof. An ellipsoid is tested against the
// facets in rounded arithmetic, or with "approx" by its box. Not for a batch; a NaN or an infinite
// entry (but the end of an interval) is Error::reach_set_explosion. A matrix zonotope holds stacked
// points.
//
// Syntax:
//           res = Z.contains(p);
//           res = Z.contains(p, method);
//           res = Z.contains(p, method, tol);
//           res = Z.contains(S);
//           res = Z.contains(S, method);
//           res = Z.contains(S, method, tol);
//           res = Z.contains(I, method, tol);
//           res = Z.contains(P, method, tol);
//           res = Z.contains(S, method, rng);
//           res = Z.contains(S, method, rng, max_eval);
//           res = Z.contains(S, method, rng, max_eval, tol);
//           res = Z.contains(E, method, rng, max_eval, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           S - a zonotope of dimension n
//           P - a set of another class and dimension n ("exact", "exact:venum", "exact:polymax")
//           I - an interval of dimension n
//           E - an ellipsoid of dimension n
//           rng - the random numbers of the searches; optional, default a fresh Rng(kSeed)
//           max_eval - the most samples of a search; optional, default max(500, 200 * generators
//             of S), 200 for E
//           p - points (..., n), one per row; for a matrix zonotope (r, c) or (N, r, c)
//           method - how containment is decided; optional, default "exact"; any string that
//             cora::choices("Zonotope.contains", "method") lists, with what each is good for: the
//             tests of the library and own ones (cora::help("register")). Other known names are
//             Error::not_supported; "approx" says up to tol that S is in Z, or nothing [1]
//           tol - how far a point or set may lie outside, max norm; optional, default 0: a true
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
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m
// CORA: matrixSet/@matZonotope/contains.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "global/tensor/derived.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/zonotope/private/priv.h"
#include "sets/zonotope/private/priv_stacking.h"
#include <utility>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Sets --------------------------------------------------------------------------------------------

/// Whether the method searches for a counterexample and draws random numbers.
bool aux_is_search(const std::string &method) {
    return method == "opt" || method.rfind("sampling", 0) == 0;
}

/// Whether the zonotope contains the zonotope S: at tol 0 by an exact test, where there is one.
bool aux_contains_zonotope(const Zonotope &Z, const Zonotope &S, ContainsRoute route, double tol) {
    if (tol == 0) {
        const std::optional<std::vector<double>> exact =
            priv_contains_exactly(Z, {priv_host_zonotope(S.compact("zeros", 0.0))}, route);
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
Mask aux_contains_points(const Zonotope &Z, const Tensor &p, ContainsRoute route, double tol) {
    // the flags have the batch shape: the shape of the rows without their entries
    Shape batch = p.shape();
    batch.pop_back();
    const Tensor columns = p.reshape({p.numel() / Z.dim(), Z.dim()}).matrix_transpose();
    const std::optional<std::vector<double>> exact =
        tol == 0 ? priv_contains_exactly(Z, aux_host_points(columns), route) : std::nullopt;
    const std::vector<double> flags =
        exact ? *exact : priv_contains_points_rounded(Z, columns, tol);
    return Mask(Tensor::like(Z.center(), flags, batch));
}

/// Whether the zonotope contains the interval I: at tol 0 by an exact test of a zonotope around I,
/// where there is one; else the interval as the zonotope of its axes.
bool aux_contains_interval(const Zonotope &Z, const Interval &I, ContainsRoute route, double tol) {
    // a zonotope is bounded, an interval with an infinite end is not
    if (!priv_all_finite(I.inf()) || !priv_all_finite(I.sup())) {
        return false;
    }
    if (tol == 0) {
        const std::optional<std::vector<double>> exact =
            priv_contains_exactly(Z, {priv_host_zonotope(priv_zonotope_around(I))}, route);
        if (exact) {
            return (*exact)[0] != 0;
        }
    }
    return priv_contains_set_rounded(Z, I.zonotope(), route, tol);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for a method that is not known.
void aux_require(const std::string &method) {
    if (!methods::zonotope_contains().has(method)) {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
    }
}

/// Raises for a batch, or for a method that is not known.
void aux_check_method(bool batch, const std::string &method) {
    if (batch) {
        CORA_FAIL(Error::not_supported, "a linear program per set: it supports a single "
                                        "zonotope, not a batch");
    }
    aux_require(method);
}

/// Whether the zonotope contains the ellipsoid E: by the support of E along the facets of Z, or
/// with "approx" by its interval.
bool aux_contains_ellipsoid(const Zonotope &Z, const Ellipsoid &E, ContainsRoute route,
                            double tol) {
    if (E.is_empty()) {
        return true;
    }
    if (route == ContainsRoute::approx) {
        return aux_contains_interval(Z, E.interval(), route, tol);
    }
    return Z.polytope().contains(E, "exact", tol);
}


// Checks ------------------------------------------------------------------------------------------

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

/// Raises if the inputs of Zonotope::contains are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Ellipsoid &E,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    if (self.elem_rank() != 1 || E.dim() != self.dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the ellipsoid must have dimension " +
                                                 std::to_string(self.dim()) +
                                                 " of a vector "
                                                 "zonotope, got " +
                                                 std::to_string(E.dim()));
    }
    aux_check_method(c.ndim() != 1 || E.q().ndim() != 1, method);
    if (method == "approx:st" || method == "approx:stDual" || method == "exact:venum" ||
        method == "opt") {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
    }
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
    // the tests of sets
    if (method == "approx:st" || method == "approx:stDual" || method == "opt" ||
        method.rfind("sampling", 0) == 0) {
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

/// A zonotope, interval or ellipsoid by its own method; else the facets of the zonotope hold S or
/// not, computed, so with a rounding tolerance.
bool aux_contains_class(const Zonotope &Z, const ContSet &S, const std::string &method,
                        Tol tol_arg) {
    if (const auto *Z2 = dynamic_cast<const Zonotope *>(&S)) {
        return Z.contains(*Z2, method, tol_arg);
    }
    if (const auto *I = dynamic_cast<const Interval *>(&S)) {
        return Z.contains(*I, method, tol_arg);
    }
    if (const auto *E = dynamic_cast<const Ellipsoid *>(&S)) {
        return Z.contains(*E, method, tol_arg);
    }
    const Polytope P(Z);
    return P.contains(S, method, resolve_tol(tol_arg, P.A().dtype()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask priv_contains_by(const Zonotope &Z, const methods::ContainsOperand &S, ContainsRoute route,
                      double tol) {
    // check inputs
    InputChecks checks;

    // 1. points, one flag each
    if (const Tensor *const *p = std::get_if<const Tensor *>(&S)) {
        return aux_contains_points(Z, **p, route, tol);
    }
    // 2. an ellipsoid
    if (const Ellipsoid *const *E = std::get_if<const Ellipsoid *>(&S)) {
        return {aux_contains_ellipsoid(Z, **E, route, tol), Z.center()};
    }
    // 3. a zonotope, or an interval
    const Zonotope *const *other = std::get_if<const Zonotope *>(&S);
    const bool held = other != nullptr
                          ? aux_contains_zonotope(Z, **other, route, tol)
                          : aux_contains_interval(Z, *std::get<const Interval *>(S), route, tol);
    // 4. one flag
    return {held, Z.center()};
}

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
    // 4. containment, by the method of that name, of the library or an own one
    return methods::zonotope_contains().call(method, *this, &S, tol);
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
    // 4. containment, by the method of that name
    return methods::zonotope_contains().call(method, *this, &I, tol);
}

bool Zonotope::contains(const ContSet &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;

    // 1. by the class of S
    return aux_contains_class(*this, S, method, tol_arg);
}

bool Zonotope::contains(const Ellipsoid &E, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, E, method);
    }

    // 1. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(E);
    // 2. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 3. containment, by the method of that name
    return methods::zonotope_contains().call(method, *this, &E, tol);
}

bool Zonotope::contains(const Zonotope &S, const std::string &method, Rng &rng,
                        std::optional<int64_t> max_eval, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, S, method);
    }

    // 1. a method that draws nothing
    if (!aux_is_search(method)) {
        return contains(S, method, tol_arg);
    }
    // 2. the operands, as above
    priv_check_places(*this, S);
    priv_check_finite(*this);
    priv_check_finite(S);
    // 3. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 4. the search with these numbers
    return priv_containment_search(*this, &S, method, rng, max_eval, tol);
}

bool Zonotope::contains(const Ellipsoid &E, const std::string &method, Rng &rng,
                        std::optional<int64_t> max_eval, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, E, method);
    }

    // 1. a method that draws nothing
    if (!aux_is_search(method)) {
        return contains(E, method, tol_arg);
    }
    // 2. the operands, as above
    priv_check_finite(*this);
    priv_check_finite(E);
    // 3. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 4. the search with these numbers
    return priv_containment_search(*this, &E, method, rng, max_eval, tol);
}

Mask Zonotope::contains(const Tensor &points, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, flattened(points), method, tol_arg);
    }

    // 1. points with the axes of the elements
    const Tensor p = flattened(points);

    // 2. operands of one backend, device and dtype, also from within an operation
    cora::detail::check_pair(c_, p);
    // 3. a NaN or an infinite entry has no answer
    aux_check_finite(*this, p);
    // 4. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 5. matrices in a matrix zonotope: one set, matrices of its shape
    if (elem_rank_ == 2) {
        return aux_contains_matrices(*this, p, method, tol);
    }
    // 6. points of a vector zonotope, by the method of that name
    return methods::zonotope_contains().call(method, *this, &p, tol);
}

Mask Zonotope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
