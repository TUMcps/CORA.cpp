// contains - whether a constrained zonotope contains points or a set
//
// "approx" (and "approx:st") proves a set by a sufficient linear program [1]: a false says nothing.
// "exact:polymax" tests against the halfspaces of the set, "sampling" (= "sampling:primal") draws
// boundary points of a constrained zonotope S, "sampling:dual" compares support functions along
// normals [3]: a false is certain. An ellipsoid or a capsule takes "exact:polymax", a polytope or a
// zonotope bundle its vertices; "approx" encloses other sets. A point p lies in the set if (p; b)
// lies in the zonotope ((c; 0), (G; A)), a linear program per point; a zonotope or an interval if
// its corners do (at most 12 generators). An empty set contains no point; tol also decides for a
// single point. Not a batch; only the verdict. At a rounding tolerance with checked programs
// (linprog_checked) exact factors prove a point (priv_point_proved). Data that is not finite is
// refused (Error::reach_set_explosion).
//
// Syntax:
//           mask = cz.contains(p);
//           mask = cz.contains(p, method);
//           mask = cz.contains(p, method, tol);
//           res = cz.contains(S, method, tol);
//           res = cz.contains(I, method, tol);
//           res = cz.contains(cz2);
//           res = cz.contains(cz2, method);
//           res = cz.contains(cz2, method, tol);
//           res = cz.contains(other, method, tol);
//           res = cz.contains(cz2, method, rng);
//           res = cz.contains(cz2, method, rng, max_eval);
//           res = cz.contains(cz2, method, rng, max_eval, tol);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           p - points (..., N, n), or one point (n)
//           S - zonotope of dimension n
//           I - interval of dimension n
//           cz2 - constrained zonotope of dimension n
//           other - a set of another class of dimension n
//           rng - the random numbers of "sampling"
//           max_eval - the number of samples (optional, default 200)
//           method - how containment is decided; optional, default "exact"; any string that
//             cora::choices("ConZonotope.contains", "method") lists, own ones included
//             (cora::help("register"))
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
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/con_zonotope/methods.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of samples of "sampling" where none is given.
constexpr int64_t kSamples = 200;


// Checks ------------------------------------------------------------------------------------------

/// Whether the method searches for a counterexample among random samples.
bool aux_is_search(const std::string &method) { return method.rfind("sampling", 0) == 0; }

/// Raises if the method is unknown.
void aux_check_method(const std::string &method) {
    if (!methods::con_zonotope_contains().has(method)) {
        CORA_FAIL(Error::no_specific_alg,
                  std::string("no algorithm '") + method + "' for this set");
    }
}

/// Raises for a method that only a constrained zonotope inside takes, asked of another set.
void aux_require_no_search(const std::string &method) {
    if (aux_is_search(method)) {
        CORA_FAIL(Error::no_specific_alg,
                  "'" + method + "' takes a constrained zonotope inside only");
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
    aux_require_no_search(method);
    if (method == "approx:st") {
        CORA_FAIL(Error::no_specific_alg, "no algorithm 'approx:st' for points");
    }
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
    aux_require_no_search(method);
    const bool by_corners = method == "exact" || method == "exact:venum";
    if (by_corners && Z.compact().nr_generators() > Zonotope::kMaxCornerGenerators) {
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


// Sampling ----------------------------------------------------------------------------------------

/// The normal of the set in the direction q: s with the largest q's among those whose support about
/// the point x0 is at most 1; nothing where the program has no solution.
std::optional<std::vector<double>>
aux_normal(const HostConZonotope &H, const std::vector<double> &x0, const std::vector<double> &q) {
    const int64_t n = H.n, m = H.m, p = H.p, nv = n + p + m;
    LinProg lp;
    lp.n = int(nv);
    lp.f.assign(std::size_t(nv), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        lp.f[std::size_t(i)] = -q[std::size_t(i)];
    }
    // |G's - A'u| <= w
    for (int64_t j = 0; j < m; ++j) {
        for (const double sign : {1.0, -1.0}) {
            std::vector<double> row(std::size_t(nv), 0.0);
            for (int64_t i = 0; i < n; ++i) {
                row[std::size_t(i)] = sign * H.G[std::size_t(i * m + j)];
            }
            for (int64_t k = 0; k < p; ++k) {
                row[std::size_t(n + k)] = -sign * H.A()[std::size_t(k * m + j)];
            }
            row[std::size_t(n + p + j)] = -1.0;
            lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
            lp.bineq.push_back(0.0);
        }
    }
    // s'(c - x0) + b'u + sum w <= 1
    std::vector<double> row(std::size_t(nv), 1.0);
    for (int64_t i = 0; i < n; ++i) {
        row[std::size_t(i)] = H.c[std::size_t(i)] - x0[std::size_t(i)];
    }
    for (int64_t k = 0; k < p; ++k) {
        row[std::size_t(n + k)] = H.b()[std::size_t(k)];
    }
    lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
    lp.bineq.push_back(1.0);
    const LinProgResult r = linprog(linprog_scale_rows(lp), false);
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    std::vector<double> s(r.x.begin(), r.x.begin() + std::ptrdiff_t(n));
    double length = 0;
    for (const double v : s) {
        length += std::abs(v);
    }
    if (!(length > 0) || !std::isfinite(length)) {
        return std::nullopt;
    }
    for (double &v : s) {
        v /= length;
    }
    return s;
}

/// Whether no sample separates S from cz: boundary points of S ("sampling:primal"), or the
/// supports along normals of cz ("sampling:dual").
bool aux_sampled(const ConZonotope &cz, const ConZonotope &S, const std::string &method, Rng &rng,
                 int64_t N, double tol) {
    if (priv_is_empty(priv_host_con_zonotope(S))) {
        return true;
    }
    const HostConZonotope H = priv_host_con_zonotope(cz);
    if (priv_is_empty(H)) {
        return false;
    }
    // how far outside counts: tol, but at least the accuracy of the samples
    const Interval box = S.interval();
    const double size = std::max(box.inf().abs().max().item(), box.sup().abs().max().item());
    const double margin = std::max(numerics::kSearchMargin, default_tol(cz.c().dtype()));
    const double reach = std::max(outside_reach(tol, size), margin * std::max(size, 1.0));
    if (method != "sampling:dual") {
        return cz.contains(S.rand_point(N, "extreme", rng), "exact", reach).all();
    }
    const std::vector<double> x0 = cz.center().data();
    const Tensor directions = cz.rand_point(N, "extreme", rng) - cz.center();
    const std::vector<double> q = directions.data();
    for (int64_t k = 0; k < N; ++k) {
        const auto first = q.begin() + std::ptrdiff_t(k * cz.dim());
        const std::optional<std::vector<double>> s =
            aux_normal(H, x0, {first, first + std::ptrdiff_t(cz.dim())});
        if (!s) {
            continue;
        }
        const Tensor d = Tensor::like(cz.c(), *s, {cz.dim()});
        if (S.support_function(d).item() > cz.support_function(d).item() + reach) {
            return false;
        }
    }
    return true;
}


// Sets of the other classes -----------------------------------------------------------------------

/// Whether cz holds the set S of a class without a method of its own here.
bool aux_contains_other(const ConZonotope &cz, const ContSet &S, const std::string &method,
                        double tol) {
    const ClassId id = S.class_id();
    const bool round = id == ClassId::ellipsoid || id == ClassId::capsule;
    const bool flat = id == ClassId::polytope || id == ClassId::zono_bundle;
    if (id == ClassId::empty_set) {
        return true;
    }
    if (id == ClassId::fullspace) {
        return false;
    }
    if (method == "approx" || method == "approx:st") {
        // a polyhedron as a constrained zonotope, else a box around the set
        if (flat) {
            if (S.representsa("emptySet")) {
                return true;
            }
            if (!S.is_bounded()) {
                return false;
            }
            // the polytope as it is, else the box around S
            const ConZonotope inside = id == ClassId::polytope
                                           ? static_cast<const Polytope &>(S).con_zonotope()
                                           : static_cast<const ZonoBundle &>(S).con_zonotope();
            return cz.contains(inside, method, tol);
        }
        if (method != "approx") {
            CORA_FAIL(Error::no_specific_alg,
                      "no algorithm '" + method + "' for a " + S.class_name());
        }
        return cz.contains(S.interval(), round ? "approx" : "exact", tol);
    }
    const bool polymax = method == "exact:polymax" || (method == "exact" && round);
    if (!(round || flat) || (round && !polymax)) {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for a " + S.class_name() +
                                              "; 'approx' proves containment only");
    }
    if (S.representsa("emptySet")) {
        return true;
    }
    if (polymax) {
        return cz.polytope().contains(S, "exact", tol);
    }
    return S.is_bounded() && cz.contains(S.vertices(), "exact", tol).all();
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

/// Raises if a set of another class does not fit.
void aux_check_set(const ConZonotope &cz, const ContSet &S, const std::string &method) {
    if (S.dim() != cz.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  ("the sets differ in dimension, " + std::to_string(cz.dim()) + " and " +
                   std::to_string(S.dim())));
    }
    if (cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  (std::string("a linear program per set: it supports a single set, "
                               "not a batch")));
    }
    aux_check_method(method);
    aux_require_no_search(method);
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

/// Whether the halfspaces of the set hold the operand.
Mask aux_polymax(const ConZonotope &cz, const methods::ConZonotopeOperand &S, double tol) {
    // 1. points (..., n) against the halfspaces of the set
    const Polytope P = cz.polytope();
    if (const Tensor *const *given = std::get_if<const Tensor *>(&S)) {
        return P.contains(**given, "exact", tol);
    }
    // 2. a set by its support along the facet normals
    const ContSet *other = nullptr;
    if (const ConZonotope *const *cz2 = std::get_if<const ConZonotope *>(&S)) {
        other = *cz2;
    } else if (const Zonotope *const *Z = std::get_if<const Zonotope *>(&S)) {
        other = *Z;
    } else {
        other = std::get<const Interval *>(S);
    }
    return {P.contains(*other, "exact", tol), cz.c()};
}

/// The verdict of the search for a point outside.
Mask aux_by_samples(const ConZonotope &cz, const methods::ConZonotopeOperand &S,
                    const std::string &method, double tol) {
    // 1. a constrained zonotope inside only
    const ConZonotope *const *other = std::get_if<const ConZonotope *>(&S);
    if (other == nullptr) {
        CORA_FAIL(Error::no_specific_alg,
                  "'" + method + "' takes a constrained zonotope inside only");
    }
    // 2. the search with the numbers of a fresh Rng
    Rng rng(kSeed);
    return {aux_sampled(cz, **other, method, rng, kSamples, tol), cz.c()};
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

Mask priv_contains_polymax(const ConZonotope &cz, const methods::ConZonotopeOperand &S,
                           double tol) {
    // check inputs
    InputChecks checks;

    // 1. whether the halfspaces of the set hold the operand
    return aux_polymax(cz, S, tol);
}

Mask priv_contains_sampled(const ConZonotope &cz, const methods::ConZonotopeOperand &S,
                           const std::string &method, double tol) {
    // check inputs
    InputChecks checks;

    // 1. the verdict of the search for a point outside
    return aux_by_samples(cz, S, method, tol);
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

bool ConZonotope::contains(const ContSet &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg, c_.dtype());
        aux_check_set(*this, S, method);
    }

    // 1. a set of a class with a method of its own
    switch (S.class_id()) {
    case ClassId::zonotope:
        return contains(static_cast<const Zonotope &>(S), method, tol_arg);
    case ClassId::interval:
        return contains(static_cast<const Interval &>(S), method, tol_arg);
    case ClassId::con_zonotope:
        return contains(static_cast<const ConZonotope &>(S), method, tol_arg);
    default:
        break;
    }
    // 2. the tolerance, of finite data only
    const double tol =
        tol_of_data(priv_finite_tol(tol_arg, c_.dtype(), *this, S), tol_arg, {c_, generators()});
    // 3. the other classes
    return aux_contains_other(*this, S, method, tol);
}

bool ConZonotope::contains(const ConZonotope &S, const std::string &method, Rng &rng,
                           std::optional<int64_t> max_eval, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg, c_.dtype());
        aux_check_con_zonotope(*this, S, method);
        if (max_eval && *max_eval <= 0) {
            CORA_FAIL(Error::wrong_value, "max_eval must be positive");
        }
    }

    // 1. a method that draws nothing
    if (!aux_is_search(method)) {
        return contains(S, method, tol_arg);
    }
    // 2. the tolerance, of finite data only
    const double tol =
        tol_of_data(priv_finite_tol(tol_arg, c_.dtype(), *this, S), tol_arg, {c_, generators()});
    // 3. the search with these numbers
    return aux_sampled(*this, S, method, rng, max_eval.value_or(kSamples), tol);
}

Mask ConZonotope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
