// contains - whether a constrained zonotope contains points, a zonotope or an interval
//
// "approx" tests a set by a sufficient linear program [1]: a false says nothing.
// A point p lies in the set if (p; b) lies in the zonotope with center (c; 0) and generators (G;
// A), a linear program per point. A zonotope or an interval lies in it if its corners (the sign
// combinations of its generators) do, which limits the generators to at most 12. An empty set
// contains no point. tol also decides whether a set that is a single point holds a point. Not a
// batch. Only the verdict is returned, no certificate and no scaling. While the programs are
// checked (linprog_checked), at a tolerance of rounding size, a point is held only if exact factors
// prove it (priv_point_proved).
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           mask = cz.contains(p);
//           mask = cz.contains(p, method);
//           mask = cz.contains(p, method, tol);
//           res = cz.contains(S, method, tol);
//           res = cz.contains(I, method, tol);
//           res = cz.contains(cz2, method, tol);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           p - points (..., N, n), or one point (n)
//           S - zonotope of dimension n
//           I - interval of dimension n
//           cz2 - constrained zonotope of dimension n
//           method - how containment is decided; optional, default "exact"; any string that
//             cora::choices("ConZonotope.contains", "method") lists: the exact test and own ones
//             (cora::help("register")). Other known names are Error::not_supported
//           tol - how far a point may lie outside, max norm (outside_reach): a program over the
//             factors, their constraints exact; optional, default: the repository tolerance
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//           res - true if the whole zonotope or interval is in the set
//
// See also: is_full_dim, Zonotope::contains
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [3] A. Kulmburg, I. Brkan, M. Althoff. "Search-based and stochastic solutions to the zonotope
//        and ellipsotope containment problems", ECC 2024.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Matthias Althoff, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@conZonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/con_zonotope/methods.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the method is refused: an unknown one, or one that is not ported.
void aux_check_method(const std::string &method) {
    const bool own = methods::con_zonotope_contains().has(method);
    const bool known = own || method == "exact:polymax" || method == "approx" ||
                       method == "approx:st" || method == "sampling" ||
                       method == "sampling:primal" || method == "sampling:dual";
    if (!known) {
        CORA_FAIL(Error::no_specific_alg,
                  std::string("no algorithm '") + method + "' for this set");
    }
    if (!own) {
        CORA_FAIL(Error::not_supported,
                  std::string("the method '") + method + "' is not ported; use 'exact'");
    }
}

/// Raises if the call is refused: a batch (a program per set), points of another dimension, or
/// a method.
void aux_check_points(const ConZonotope &cz, const Tensor &p, const std::string &method) {
    if (!is_vector(p, cz.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  ("the points must be (..., " + std::to_string(cz.dim()) +
                   "), one per row, got the shape " + shape_text(p.shape())));
    }
    if (cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  (std::string("a linear program per set: it supports a single set, "
                               "not a batch")));
    }
    aux_check_method(method);
}

/// The same for a zonotope: also, one with more generators than the corners can be tested for.
void aux_check_zonotope(const ConZonotope &cz, const Zonotope &Z, const std::string &method) {
    if (Z.dim() != cz.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  ("the sets differ in dimension, " + std::to_string(cz.dim()) + " and " +
                   std::to_string(Z.dim())));
    }
    if (cz.c().ndim() != 1 || Z.center().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  (std::string("a linear program per set: it supports a single set, "
                               "not a batch")));
    }
    aux_check_method(method);
    if (method != "approx" && Z.compact().nr_generators() > Zonotope::kMaxCornerGenerators) {
        CORA_FAIL(Error::not_supported,
                  (std::string("a set of more than 12 generators has too many corners to "
                               "test one by one")));
    }
}


/// Raises if the sets differ in dimension, or one is a batch.
void aux_check_con_zonotope(const ConZonotope &cz, const ConZonotope &S,
                            const std::string &method) {
    if (S.dim() != cz.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  ("the sets differ in dimension, " + std::to_string(cz.dim()) + " and " +
                   std::to_string(S.dim())));
    }
    if (cz.c().ndim() != 1 || S.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  (std::string("a linear program per set: it supports a single set, "
                               "not a batch")));
    }
    aux_check_method(method);
}


// Points ------------------------------------------------------------------------------------------

/// The flags (N) of the points of P (n, N) that exact factors prove in the set.
Tensor aux_flags_proved(const ConZonotope &cz, const Tensor &P, double tol) {
    const HostConZonotope H = priv_host_con_zonotope(cz);
    const std::vector<double> x = P.matrix_transpose().data();
    std::vector<double> flags;
    for (auto p = x.begin(); p != x.end(); p += H.n) {
        flags.push_back(priv_point_proved(H, {p, p + H.n}, tol) ? 1.0 : 0.0);
    }
    return Tensor::like(P, flags, Shape{P.shape().back()});
}

/// The flags (N) of the points of P (n, N) against the single constrained zonotope: the zonotope
/// of the centers and generators extended by the constraints holds the points extended by the
/// offsets.
Tensor aux_flags_points(const ConZonotope &cz, const Tensor &P, double tol) {
    // up to rounding, checked: only with a proof
    if (distance_beyond_rounding(tol) == 0 && P.numel() > 0 &&
        linprog_checked_for({cz.c(), cz.generators(), cz.A(), P})) {
        return aux_flags_proved(cz, P, tol);
    }
    const ConZonotope compacted = priv_compact(cz);
    const int64_t N = P.shape().back(), p = compacted.A().shape()[0];
    const HostConZonotope H = priv_host_con_zonotope(compacted);
    // an empty set holds no point
    if (priv_is_empty(H) || N == 0) {
        return P.full_like(Shape{N}, 0.0);
    }
    // a set that is a point: every point lies within tol of it
    const Interval box = compacted.interval();
    if (within_distance(box.inf(), box.sup(), tol).min().item() == 1.0) {
        const Tensor point = compacted.center().expand_dims(-1);
        return within_distance(P, point.broadcast_to(P.shape()), tol).min(-2);
    }
    // at a distance, a program per point over the factors with their constraints
    if (distance_beyond_rounding(tol) > 0) {
        const std::vector<double> A = compacted.A().detach().data();
        const auto m = std::ptrdiff_t(compacted.A().shape()[1]);
        std::vector<std::vector<double>> rows;
        for (auto row = A.begin(); std::ptrdiff_t(rows.size()) < p; row += m) {
            rows.emplace_back(row, row + m);
        }
        const std::vector<double> flags = priv_generators_within(
            compacted.c(), compacted.generators(), rows, compacted.b().detach().data(), P, tol);
        return Tensor::like(P, flags, Shape{N});
    }
    const Tensor extended_center = Tensor::concat(
        {compacted.c().expand_dims(-1), zeros_block(compacted.c().expand_dims(-1), p, 1)}, -2);
    Tensor extended_generators =
        Tensor::concat({compacted.generators().matrix_transpose(), compacted.A()}, -2);
    const Tensor offsets = priv_b_column(compacted).broadcast_to({p, N});
    return Zonotope(extended_center.squeeze(-1), extended_generators.matrix_transpose())
        .contains(Tensor::concat({P, offsets}, -2).matrix_transpose(), "exact", tol)
        .tensor();
}

/// The flags of the points (..., n), of their batch shape; the test runs on columns (n, N).
Mask aux_flags_rows(const ConZonotope &cz, const Tensor &p, double tol) {
    Shape batch = p.shape();
    batch.pop_back();
    const int64_t n = cz.dim();
    const Tensor flags =
        aux_flags_points(cz, p.reshape({p.numel() / n, n}).matrix_transpose(), tol);
    return Mask(flags.reshape(batch));
}

/// Whether the single constrained zonotope holds every point of P (n, N); no point at all is held.
bool aux_contains_points(const ConZonotope &cz, const Tensor &P, double tol) {
    return Mask(aux_flags_points(cz, P, tol)).all();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::contains are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol_arg, const Tensor &c, const Tensor &p,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    aux_check_points(self, p, method);
}

/// Raises if the inputs of ConZonotope::contains are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol_arg, const Tensor &c,
                      const Zonotope &S, const std::string &method) {
    check_tol(tol_arg, c.dtype());
    aux_check_zonotope(self, S, method);
}

/// Raises if the inputs of ConZonotope::contains are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol_arg, const Tensor &c,
                      const Interval &I, const std::string &method) {
    check_tol(tol_arg, c.dtype());
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the interval must have column bounds, got the shape " +
                      shape_text(I.inf().shape()));
    }
    aux_check_zonotope(self, I.zonotope(), method);
}

/// Whether the set holds S: true if S is empty, else by the linear program, or by the vertices.
bool aux_contains_con_zonotope(const ConZonotope &cz, const ConZonotope &S, bool approx,
                               double tol) {
    if (priv_is_empty(priv_host_con_zonotope(S))) {
        return true;
    }
    if (priv_is_empty(priv_host_con_zonotope(cz))) {
        return false;
    }
    if (approx) {
        return priv_containment_ah(cz, S, tol);
    }
    return aux_contains_points(cz, S.vertices().matrix_transpose(), tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask priv_contains_approx(const ConZonotope &cz, const methods::ConZonotopeOperand &S, double tol) {
    // check inputs
    InputChecks checks;

    // 1. points as by the exact test
    if (std::holds_alternative<const Tensor *>(S)) {
        return priv_contains_by(cz, S, tol);
    }
    // 2. a constrained zonotope
    if (const ConZonotope *const *other = std::get_if<const ConZonotope *>(&S)) {
        return {aux_contains_con_zonotope(cz, **other, true, tol), cz.c()};
    }
    // 3. a zonotope or an interval as one without constraints
    const Zonotope *const *other = std::get_if<const Zonotope *>(&S);
    const Zonotope Z = other != nullptr ? **other : std::get<const Interval *>(S)->zonotope();
    return {aux_contains_con_zonotope(cz, ConZonotope(Z.center(), Z.generators()), true, tol),
            cz.c()};
}

Mask priv_contains_by(const ConZonotope &cz, const methods::ConZonotopeOperand &S, double tol) {
    // check inputs
    InputChecks checks;

    // 1. points (..., n), one flag each
    if (const Tensor *const *given = std::get_if<const Tensor *>(&S)) {
        return aux_flags_rows(cz, **given, tol);
    }
    // 2. a constrained zonotope by its vertices
    if (const ConZonotope *const *other = std::get_if<const ConZonotope *>(&S)) {
        return {aux_contains_con_zonotope(cz, **other, false, tol), cz.c()};
    }
    // 3. a zonotope; an interval is the zonotope of its axes
    const Zonotope *const *other = std::get_if<const Zonotope *>(&S);
    const Zonotope Z = other != nullptr ? **other : std::get<const Interval *>(S)->zonotope();
    // 4. a convex set holds a zonotope exactly if it holds its corners
    return {aux_contains_points(cz, Z.compact().corners().matrix_transpose(), tol), cz.c()};
}

Mask ConZonotope::contains(const Tensor &points, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, flattened(points), method);
    }

    // 1. points with the axes of the elements
    const Tensor p = flattened(points);

    // 2. the tolerance, of finite data only
    const double tol =
        tol_of_data(priv_finite_tol(tol_arg, c_.dtype(), *this, p), tol_arg, {c_, generators()});

    // 3. by the method of that name, of the library or an own one
    return methods::con_zonotope_contains().call(method, *this, &p, tol);
}

bool ConZonotope::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, S, method);
    }

    // 1. the tolerance, of finite data only
    const double tol =
        tol_of_data(priv_finite_tol(tol_arg, c_.dtype(), *this, S), tol_arg, {c_, generators()});

    // 2. by the method of that name, of the library or an own one
    return methods::con_zonotope_contains().call(method, *this, &S, tol);
}

bool ConZonotope::contains(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, I, method);
    }

    // 1. the tolerance, of finite data only
    const double tol =
        tol_of_data(priv_finite_tol(tol_arg, c_.dtype(), *this, I), tol_arg, {c_, generators()});
    // 2. by the method of that name, of the library or an own one
    return methods::con_zonotope_contains().call(method, *this, &I, tol);
}

bool ConZonotope::contains(const ConZonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg, c_.dtype());
        aux_check_con_zonotope(*this, S, method);
    }

    // 1. the tolerance, of finite data only
    const double tol =
        tol_of_data(priv_finite_tol(tol_arg, c_.dtype(), *this, S), tol_arg, {c_, generators()});

    // 2. by the method of that name, of the library or an own one
    return methods::con_zonotope_contains().call(method, *this, &S, tol);
}

Mask ConZonotope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
