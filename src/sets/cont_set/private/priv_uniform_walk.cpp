// priv_uniform_walk - uniformly distributed points of a bounded convex set by a random walk
//
// Hit and run [1] goes to a uniform point of the chord along a random direction. The ball walk [2]
// goes to a random point near the current one, in the axes of the basis scaled by the half widths
// of the set, and tries again outside. The billiard walk [3] flies a random length along a random
// direction and is reflected at the boundary; after 10 n reflections it starts again. The points of
// a walk follow the uniform distribution in the limit and are not independent of each other. A set
// without an interior is walked in its own directions.
//
// Syntax:
//           std::vector<double> points = priv_uniform_walk(body, type, N, rng);
//
// Inputs:
//           body - the set: a start point, a basis of its directions, its size and its boundary
//           type - which walk:
//             "uniform:hitAndRun"      hit and run
//             "uniform:ballWalk"       the ball walk
//             "uniform:billiardWalk"   the billiard walk
//           N - the number of points
//           rng - the random generator
//
// Outputs:
//           points - the points, row after row (N * n)
//
// See also: Polytope::rand_point, ConZonotope::rand_point
//
// References:
//    [1] R. L. Smith. "Efficient Monte Carlo procedures for generating points uniformly
//        distributed over bounded regions", Operations Research, 1984.
//    [2] R. Kannan, L. Lovasz, M. Simonovits. "Random walks and an O*(n^5) volume algorithm for
//        convex bodies", Random Structures and Algorithms, 1997.
//    [3] B. T. Polyak, E. N. Gryazina. "Billiard walk - a new sampling algorithm for control and
//        optimization", IFAC Proceedings Volumes, 2014.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg, Severin Prenitzer
// CORA: contSet/@polytope/randPoint_.m
// CORA: contSet/@zonotope/randPoint_.m
// CORA: contSet/@conZonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_uniform_walk.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Vectors -----------------------------------------------------------------------------------------

using Vec = std::vector<double>;

double aux_dot(const Vec &a, const Vec &b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// x + step * d.
Vec aux_moved(const Vec &x, double step, const Vec &d) {
    Vec y = x;
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] += step * d[i];
    }
    return y;
}

/// The combination of the basis vectors with the weights z.
Vec aux_combined(const WalkBody &body, const Vec &z) {
    Vec d(body.start.size(), 0.0);
    for (std::size_t k = 0; k < z.size(); ++k) {
        for (std::size_t i = 0; i < d.size(); ++i) {
            d[i] += z[k] * body.basis[k][i];
        }
    }
    return d;
}

/// The weights of a uniformly distributed unit vector in the span of the basis.
Vec aux_unit_weights(const WalkBody &body, Rng &rng) {
    Vec z(body.basis.size());
    rng.normal(z.data(), z.size(), 1.0);
    const double norm = std::sqrt(aux_dot(z, z));
    for (double &x : z) {
        x /= norm;
    }
    return z;
}

/// The boundary from x along d, which a bounded set has.
BoundaryHit aux_boundary(const WalkBody &body, const Vec &x, const Vec &d) {
    BoundaryHit hit = body.boundary(x, d);
    if (!std::isfinite(hit.step)) {
        CORA_FAIL(Error::special_error, "The set is either empty or unbounded, therefore one "
                                        "cannot sample it uniformly by a walk.");
    }
    return hit;
}

/// The direction d reflected at the normal, both in the span of the basis; again of length one.
Vec aux_reflected(const WalkBody &body, const Vec &d, const Vec &normal) {
    Vec z(body.basis.size());
    for (std::size_t k = 0; k < z.size(); ++k) {
        z[k] = aux_dot(body.basis[k], normal);
    }
    const Vec s = aux_combined(body, z);
    Vec r = aux_moved(d, -2 * aux_dot(d, s) / aux_dot(s, s), s);
    const double norm = std::sqrt(aux_dot(r, r));
    for (double &x : r) {
        x /= norm;
    }
    return r;
}


// The walks ---------------------------------------------------------------------------------------

/// The next point of hit and run: uniform on the chord through x.
Vec aux_hit_and_run(const WalkBody &body, const Vec &x, Rng &rng) {
    const Vec d = aux_combined(body, aux_unit_weights(body, rng));
    double upper = aux_boundary(body, x, d).step;
    double lower = -aux_boundary(body, x, aux_moved(Vec(d.size(), 0.0), -1.0, d)).step;
    if (upper < lower) {
        upper = lower = 0.0; // x is on the boundary up to rounding
    }
    double fraction = 0.0;
    rng.uniform(&fraction, 1, 0.0, 1.0);
    return aux_moved(x, lower + fraction * (upper - lower), d);
}

/// The next point of the ball walk: uniform in the scaled ball of radius 1 / sqrt(k) around x,
/// tried again while it is outside.
Vec aux_ball(const WalkBody &body, const Vec &x, Rng &rng) {
    const auto k = double(body.basis.size());
    while (true) {
        Vec z = aux_unit_weights(body, rng);
        const double radius = std::pow(rng.uniform(0.0, 1.0), 1 / k) / std::sqrt(k);
        for (std::size_t i = 0; i < z.size(); ++i) {
            z[i] *= radius * body.half_widths[i];
        }
        const Vec d = aux_combined(body, z);
        if (aux_boundary(body, x, d).step >= 1.0) {
            return aux_moved(x, 1.0, d);
        }
    }
}

/// The next point of the billiard walk: at the end of a path from x of random length.
Vec aux_billiard(const WalkBody &body, const Vec &x, Rng &rng) {
    const double size = std::sqrt(aux_dot(body.half_widths, body.half_widths));
    while (true) {
        double length = -size * std::log(rng.uniform(0.0, 1.0));
        Vec at = x, d = aux_combined(body, aux_unit_weights(body, rng));
        for (std::size_t reflections = 0; reflections <= 10 * x.size(); ++reflections) {
            const BoundaryHit hit = aux_boundary(body, at, d);
            if (length <= hit.step) {
                return aux_moved(at, length, d);
            }
            // stop just before the boundary, so that rounding does not leave the set
            const double step = hit.step > 0 ? hit.step * (1 - numerics::kDegenerateZonotope) : 0.0;
            at = aux_moved(at, step, d);
            length -= step;
            d = aux_reflected(body, d, hit.normal);
        }
    }
}

/// The point after x; a set of one point repeats it.
Vec aux_next(const WalkBody &body, const std::string &type, const Vec &x, Rng &rng) {
    if (body.basis.empty()) {
        return x;
    }
    if (type == "uniform:hitAndRun") {
        return aux_hit_and_run(body, x, rng);
    }
    if (type == "uniform:ballWalk") {
        return aux_ball(body, x, rng);
    }
    if (type == "uniform:billiardWalk") {
        return aux_billiard(body, x, rng);
    }
    CORA_FAIL(Error::wrong_value, "unknown type '" + type + "'");
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<double> priv_uniform_walk(const WalkBody &body, const std::string &type, int64_t N,
                                      Rng &rng) {
    // 1. the walk begins at the start point
    std::vector<double> x = body.start, points;
    // 2. the points one after the other
    for (int64_t k = 0; k < N; ++k) {
        // 2.a the next point of the walk
        x = aux_next(body, type, x, rng);
        // 2.b as the next row
        points.insert(points.end(), x.begin(), x.end());
    }
    // 3. all of them
    return points;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
