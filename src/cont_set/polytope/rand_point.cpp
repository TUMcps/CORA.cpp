// rand_point - random points of a polytope
//
// Type "standard" takes a random convex combination of n + 1 extreme points, "extreme" an extreme
// point in a random direction (for an unbounded set along a random row), "uniform:hitAndRun" the
// walk of hit and run from a "standard" point, for full-dimensional sets. R^n gets Gaussian points,
// the empty set none (0, n). The points are drawn from rng. Not a batch.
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
//             "standard" (default)   a random convex combination of extreme points
//             "extreme"              an extreme point in a random direction
//             "uniform:hitAndRun"    a hit-and-run walk, uniform in the set
//             any other "uniform:..." walk   Error::not_supported
//
// Outputs:
//           p - the points (N, n), N = num_samples
//
// See also: Polytope::support_function, Polytope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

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

/// num_samples points of hit and run: a random direction, a uniform point on the chord through the
/// current point.
Rows aux_hit_and_run(const Host &host, int64_t num_samples, Rng &rng) {
    const HostH &H = host.H;
    const std::size_t n = std::size_t(H.n);
    Row current = aux_standard(host, true, rng);
    Rows points;
    for (int64_t k = 0; k < num_samples; ++k) {
        Row direction(n);
        rng.normal(direction.data(), n, 1.0);
        const double norm = priv_norm(direction);
        for (double &x : direction) {
            x /= norm;
        }
        // the chord: the rows bound the step from above (A d > 0) and from below (A d < 0)
        double upper = kInf, lower = -kInf;
        for (std::size_t i = 0; i < H.A.size(); ++i) {
            const double slope = priv_dot(H.A[i], direction);
            const double step = (H.b[i] - priv_dot(H.A[i], current)) / slope;
            if (slope > 0) {
                upper = std::min(upper, step);
            }
            if (slope < 0) {
                lower = std::max(lower, step);
            }
        }
        if (!std::isfinite(upper) || !std::isfinite(lower)) {
            CORA_FAIL(Error::special_error,
                      "The polytope is either empty or unbounded, therefore one cannot sample it "
                      "uniformly using the hit-and-run algorithm.");
        }
        if (upper < lower) {
            upper = lower = 0.0;
        }
        // a uniform point on the chord
        double fraction = 0.0;
        rng.uniform(&fraction, 1, 0.0, 1.0);
        const double step = lower + fraction * (upper - lower);
        for (std::size_t i = 0; i < n; ++i) {
            current[i] += step * direction[i];
        }
        points.push_back(current);
    }
    return points;
}

/// The (num_samples, n) tensor of the points, on the backend of `like`.
Tensor aux_matrix(const Tensor &like, int64_t n, const Rows &points) {
    return priv_points_tensor(like, n, points);
}


// Steps -------------------------------------------------------------------------------------------

/// Fails if the hit-and-run walk has no bounded polytope with an interior.
void aux_require_walkable(bool full_dim, bool bounded) {
    if (!(full_dim && bounded)) {
        CORA_FAIL(Error::special_error,
                  std::string("The hit-and-run walk needs a bounded polytope with an interior."));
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

/// num_samples points of the hit-and-run walk; the polytope must be bounded with an interior.
Rows aux_walk(const Polytope &P, const Host &host, bool bounded, int64_t num_samples, Rng &rng) {
    aux_require_walkable(P.is_full_dim(), bounded);
    return aux_hit_and_run(host, num_samples, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the number of points is not positive, the type is unknown or not ported, or the
/// polytope is a batch.
void aux_check_inputs(int64_t num_samples, const std::string &type, const Tensor &like) {
    // the count and the type are checked before the set is read
    if (!(num_samples >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "rand_point: the number of points must be a positive integer, got " +
                      std::to_string(num_samples));
    }
    if (!(type == "standard" || type == "extreme" || type == "uniform:hitAndRun" ||
          type == "uniform" || type == "uniform:billiardWalk" || type == "uniform:ballWalk")) {
        CORA_FAIL(Error::no_specific_alg, "rand_point: no algorithm '" + type + "' for a polytope");
    }
    if (!(type == "standard" || type == "extreme" || type == "uniform:hitAndRun")) {
        CORA_FAIL(Error::not_supported,
                  "rand_point: the walk '" + type + "' is not ported; use uniform:hitAndRun");
    }
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("rand_point: it supports a single polytope, not a batch"));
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
    // 4. the set on the host
    const Host host = aux_host(*this);
    // 5. whether it is bounded
    const bool bounded = priv_polytope_is_bounded(*this);
    // 6. the walk of hit and run
    if (type == "uniform:hitAndRun") {
        return aux_matrix(like, dim(), aux_walk(*this, host, bounded, num_samples, rng));
    }
    // 7. else a sampler call per point
    return aux_matrix(like, dim(), aux_samples(host, type, bounded, num_samples, rng));
}

Tensor Polytope::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
