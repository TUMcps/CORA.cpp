// rand_point - random points of a polytope
//
// Type "standard" takes a random convex combination of n + 1 extreme points, "extreme" an extreme
// point in a random direction (for an unbounded set along a random row). The "uniform" types are
// walks from a "standard" point (priv_uniform_walk), for bounded sets; a set without an interior is
// walked in its affine hull. "gaussian" is rand_point_gaussian. R^n gets Gaussian points, the empty
// set none (0, n). The points are drawn from rng. Not a batch. While the programs are checked
// (linprog_checked), the points of a halfspace form are proved to hold every row up to rounding.
//
// Syntax:
//           p = P.rand_point();
//           p = P.rand_point(num_samples);
//           p = P.rand_point(num_samples, rng);
//           p = P.rand_point(num_samples, type);
//           p = P.rand_point(num_samples, type, rng);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           num_samples - the number of points, a positive integer, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - which points are drawn:
//             "standard" (default)     a random convex combination of extreme points
//             "extreme"                an extreme point in a random direction
//             "uniform"                a billiard walk
//             "uniform:hitAndRun"      uniform on chords of random directions
//             "uniform:billiardWalk"   paths that the boundary reflects
//             "uniform:ballWalk"       small random steps
//             "gaussian"               normally distributed (rand_point_gaussian)
//
// Outputs:
//           p - the points (N, n), N = num_samples
//
// See also: Polytope::support_function, Polytope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/cont_set/private/priv_uniform_walk.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const Polytope &S, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, type, rng);
}

constexpr double kInf = std::numeric_limits<double>::infinity();


// The host form -----------------------------------------------------------------------------------

/// The set on the host: its halfspaces (a single set), and its vertices if it has the vertex form.
struct Host {
    HostH H;
    Rows vertices;
    bool vertex_form = false;
};

/// The point of the set that maximizes d'x (the first one of the vertices, a linear program else).
Row aux_support_point(const Host &host, const Row &d) {
    if (host.vertex_form) {
        std::size_t best = 0;
        for (std::size_t k = 1; k < host.vertices.size(); ++k) {
            if (priv_dot(d, host.vertices[k]) > priv_dot(d, host.vertices[best])) {
                best = k;
            }
        }
        return host.vertices[best];
    }
    return priv_support(host.H, d, true).x;
}


// The samplers ------------------------------------------------------------------------------------

/// An extreme point in a random direction; for an unbounded set along a random row of [A; Ae; -Ae].
Row aux_extreme(const Host &host, bool bounded, Rng &rng) {
    const std::size_t n = std::size_t(host.H.n);
    Row d(n);
    if (!bounded) {
        const Rows rows = priv_equality_to_inequality(host.H).first;
        double pick = 0.0;
        rng.uniform(&pick, 1, 0.0, double(rows.size()));
        return aux_support_point(host, rows[std::min(rows.size() - 1, std::size_t(pick))]);
    }
    rng.uniform(d.data(), n, -0.5, 0.5);
    const double norm = priv_norm(d);
    for (double &x : d) {
        x /= norm;
    }
    return aux_support_point(host, d);
}

/// A random convex combination of n + 1 extreme points.
Row aux_standard(const Host &host, bool bounded, Rng &rng) {
    const std::size_t n = std::size_t(host.H.n);
    Row weights(n + 1), point(n, 0.0);
    rng.uniform(weights.data(), weights.size(), 0.0, 1.0);
    double sum = 0.0;
    for (const double w : weights) {
        sum += w;
    }
    for (const double w : weights) {
        const Row extreme = aux_extreme(host, bounded, rng);
        for (std::size_t i = 0; i < n; ++i) {
            point[i] += extreme[i] * w / sum;
        }
    }
    return point;
}

/// The way from x along d to the first row in the way, and that row. Along a flat set the rows that
/// hold it with equality have a slope of rounding only and are not in the way.
BoundaryHit aux_first_row(const HostH &H, bool flat, const Row &x, const Row &d) {
    double step = kInf;
    std::size_t first = 0;
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        const double slope = priv_dot(H.A[i], d);
        const double least =
            flat ? numerics::kDegenerateZonotope * priv_norm(H.A[i]) * priv_norm(d) : 0.0;
        if (slope > least) {
            const double way = (H.b[i] - priv_dot(H.A[i], x)) / slope;
            if (way < step) {
                step = way;
                first = i;
            }
        }
    }
    return {step, H.A.empty() ? Row(x.size(), 0.0) : H.A[first]};
}

/// The polytope as a walk sees it, from a "standard" point.
WalkBody aux_walk_body(const Polytope &P, const Host &host, Rng &rng) {
    WalkBody body;
    body.start = aux_standard(host, true, rng);
    const bool full = priv_polytope_full_dim_tolerance(P);
    const std::size_t n = body.start.size();
    // the directions as columns: the axes, or a basis of the affine hull
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    const Tensor X = full ? like.eye_like(int64_t(n)) : P.is_full_dim_subspace().second;
    const std::vector<double> x = X.data();
    const std::size_t k = n == 0 ? 0 : x.size() / n;
    for (std::size_t j = 0; j < k; ++j) {
        Row direction(n), opposite(n);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = x[i * k + j];
            opposite[i] = -direction[i];
        }
        const double width = priv_dot(direction, aux_support_point(host, direction)) +
                             priv_dot(opposite, aux_support_point(host, opposite));
        body.half_widths.push_back(width / 2);
        body.basis.push_back(std::move(direction));
    }
    body.boundary = [&H = host.H, full](const Row &at, const Row &d) {
        return aux_first_row(H, !full, at, d);
    };
    return body;
}

/// The (num_samples, n) tensor of the points, on the backend of `like`.
Tensor aux_matrix(const Tensor &like, int64_t n, const Rows &points) {
    return priv_points_tensor(like, n, points);
}


// Steps -------------------------------------------------------------------------------------------

/// Fails if the polytope is unbounded: there is no uniform distribution on it.
void aux_require_bounded(bool bounded) {
    if (!bounded) {
        CORA_FAIL(Error::special_error, "The uniform walks need a bounded polytope.");
    }
}

/// num_samples Gaussian points (num_samples, n) on the backend of `like`.
Tensor aux_gaussian(const Tensor &like, int64_t n, int64_t num_samples, Rng &rng) {
    std::vector<double> flat(std::size_t(n * num_samples));
    rng.normal(flat.data(), flat.size(), 1.0);
    return Tensor::like(like, flat, {n, num_samples}).matrix_transpose();
}

/// The set on the host: its halfspaces, and its vertices if it has the vertex form.
Host aux_host(const Polytope &P) {
    Host host;
    host.H = priv_host_h(P.constraints());
    host.vertex_form = P.is_v_rep();
    if (host.vertex_form) {
        host.vertices = priv_polytope_vertices(P);
    }
    return host;
}

/// num_samples points of the polytope of the type "standard" or "extreme", one sampler call each.
Rows aux_samples(const Host &host, const std::string &type, bool bounded, int64_t num_samples,
                 Rng &rng) {
    Rows points;
    for (int64_t k = 0; k < num_samples; ++k) {
        points.push_back(type == "standard" ? aux_standard(host, bounded, rng)
                                            : aux_extreme(host, bounded, rng));
    }
    return points;
}

/// num_samples points of the walk of that type; "uniform" is the billiard walk.
Tensor aux_walk(const Polytope &P, const Host &host, const std::string &type, bool bounded,
                int64_t num_samples, Rng &rng) {
    aux_require_bounded(bounded);
    const std::string walk = type == "uniform" ? "uniform:billiardWalk" : type;
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    return Tensor::like(like,
                        priv_uniform_walk(aux_walk_body(P, host, rng), walk, num_samples, rng),
                        {num_samples, P.dim()});
}


/// num_samples points of a set that is neither empty nor R^n.
Tensor aux_points(const Polytope &P, int64_t num_samples, const std::string &type, Rng &rng) {
    // normal draws, those outside the set drawn again
    if (type == "gaussian") {
        return P.rand_point_gaussian(num_samples, 0.7, rng);
    }
    // the set on the host, and whether it is bounded
    const Host host = aux_host(P);
    const bool bounded = priv_polytope_solver_bounded(P);
    // a walk, or a sampler call per point
    return type.starts_with("uniform")
               ? aux_walk(P, host, type, bounded, num_samples, rng)
               : aux_matrix(P.is_h_rep() ? P.A() : P.V(), P.dim(),
                            aux_samples(host, type, bounded, num_samples, rng));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the number of points is not positive, the type is unknown or not ported, or the
/// polytope is a batch.
void aux_check_inputs(int64_t num_samples, const std::string &type, const Tensor &like) {
    // the count and the type are checked before the set is read
    if (!(num_samples >= 1)) {
        CORA_FAIL(Error::wrong_value, "the number of points must be a positive integer, got " +
                                          std::to_string(num_samples));
    }
    if (!(type == "standard" || type == "extreme" || type == "uniform:hitAndRun" ||
          type == "uniform" || type == "uniform:billiardWalk" || type == "uniform:ballWalk" ||
          type == "gaussian")) {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + type + "' for a polytope");
    }
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single polytope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Polytope::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. standard points
    return rand_point(num_samples, "standard", rng);
}

Tensor Polytope::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples, type, is_h_rep() ? A_ : V_);
    }

    // 1. the backend of the points
    const Tensor &like = is_h_rep() ? A_ : V_;
    // 2. R^n: Gaussian points
    if (priv_is_fullspace(*this)) {
        return aux_gaussian(like, dim(), num_samples, rng);
    }
    // 3. the empty set: none
    if (priv_polytope_is_empty(*this)) {
        return like.zeros_like({0, dim()});
    }
    // 4. the points
    Tensor points = aux_points(*this, num_samples, type, rng);
    // 5. checked: they lie in the set
    priv_require_proved([&] {
        return is_v_rep() || priv_points_hold(priv_host_h(constraints()), priv_host_points(points),
                                              kPointsProved);
    });
    return points;
}

Tensor Polytope::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
