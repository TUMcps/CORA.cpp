// rand_point - random points of a spectrahedral shadow
//
// Walks in the affine span of a bounded set, each step a program for the end of a chord:
// "standard", "uniform" and "uniform:hitAndRun" draw a point of a random chord; "extreme" goes on
// to the boundary; "uniform:ballWalk" steps in a small ball; "uniform:billiardWalk" reflects a path
// of random length at the boundary. While the programs are checked (linprog_checked), every point
// is proved to lie in the set, up to the accuracy of the solver (contains).
//
// Syntax:
//           Tensor p = S.rand_point(num_samples);
//           Tensor p = S.rand_point(num_samples, type);
//           Tensor p = S.rand_point(num_samples, type, rng);
//
// Inputs:
//           S - a bounded spectrahedral shadow of dimension n
//           num_samples - the number of points
//           type - "standard" (default), "uniform", "uniform:hitAndRun", "extreme",
//             "uniform:ballWalk" or "uniform:billiardWalk"
//           rng - the random number generator
//
// Outputs:
//           p - the points (num_samples, n), none for the empty set
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The walk ----------------------------------------------------------------------------------------

using Vector = std::vector<double>;

/// The walk of a set: its points are c + G' beta.
struct Walk {
    const SpectraShadow &S;
    Vector c, G;              ///< the center and the generators
    std::vector<Vector> X;    ///< a basis of the span, by columns
    std::size_t n = 0, m = 0; ///< the dimension and the number of variables

    /// The point of the variables.
    Vector point(const Vector &beta) const { return priv_point(S, beta); }

    /// A random unit direction of the span.
    Vector direction(Rng &rng) const {
        const Vector w = rng.normal(X.size(), 1.0);
        Vector d(n, 0.0);
        for (std::size_t l = 0; l < X.size(); ++l) {
            for (std::size_t i = 0; i < n; ++i) {
                d[i] += w[l] * X[l][i];
            }
        }
        double square = 0.0;
        for (const double v : d) {
            square += v * v;
        }
        for (double &v : d) {
            v /= std::sqrt(square);
        }
        return d;
    }

    /// The chord from the point of beta along d: the variables and the length lambda of its end,
    /// and the normal there.
    ShadowOptimum chord(const Vector &beta, const Vector &d) const {
        const Vector x = point(beta);
        LinProg lp;
        lp.n = int(m + 1);
        lp.f.assign(m + 1, 0.0);
        lp.f[m] = -1.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < m; ++j) {
                lp.Aeq.push_back(G[j * n + i]);
            }
            lp.Aeq.push_back(-d[i]);
            lp.beq.push_back(x[i] - c[i]);
        }
        ShadowOptimum r = priv_minimize(S.A(), lp);
        // a start on the boundary may fail to be a point by rounding: the chord has no length
        if (r.status != ShadowOptimum::Status::optimal) {
            r.x = beta;
            r.x.push_back(0.0);
            r.dual_eq.clear();
        }
        r.x.back() = std::max(r.x.back(), 0.0);
        return r;
    }
};


// The steps ---------------------------------------------------------------------------------------

/// The variables a share t of the way from a to b: a point of the set, as a and b are.
Vector aux_between(const Vector &a, const Vector &b, double t) {
    Vector beta = a;
    for (std::size_t j = 0; j < beta.size(); ++j) {
        beta[j] += t * (b[j] - a[j]);
    }
    return beta;
}

/// A random point of a random chord through the point of beta.
Vector aux_hit_and_run(const Walk &w, const Vector &beta, Rng &rng) {
    Vector d = w.direction(rng);
    const Vector upper = w.chord(beta, d).x;
    for (double &v : d) {
        v = -v;
    }
    const Vector lower = w.chord(beta, d).x;
    // the chord runs from lower to upper, the start at its share of the length
    return aux_between(Vector(lower.begin(), lower.end() - 1),
                       Vector(upper.begin(), upper.end() - 1), rng.uniform(0.0, 1.0));
}

/// The end of a billiard path of a random length from the point of beta.
Vector aux_billiard(const Walk &w, const Vector &start, double tau, Rng &rng) {
    Vector beta = start, d = w.direction(rng);
    double length = -tau * std::log(rng.uniform(0.0, 1.0));
    // the path is drawn anew after 10 n reflections, and given up after 100 paths
    for (std::size_t step = 1; step <= 100 * 10 * w.n; ++step) {
        const ShadowOptimum end = w.chord(beta, d);
        const double lambda = end.x.back();
        const Vector next(end.x.begin(), end.x.end() - 1);
        if (length <= lambda) {
            return aux_between(beta, next, lambda > 0.0 ? length / lambda : 0.0);
        }
        // reflect at the normal of the boundary, the multiplier of the chord, within the span
        Vector s(w.n, 0.0);
        for (const Vector &column : w.X) {
            double part = 0.0;
            for (std::size_t i = 0; i < w.n && i < end.dual_eq.size(); ++i) {
                part += column[i] * end.dual_eq[i];
            }
            for (std::size_t i = 0; i < w.n; ++i) {
                s[i] += part * column[i];
            }
        }
        double square = 0.0, along = 0.0;
        for (std::size_t i = 0; i < w.n; ++i) {
            square += s[i] * s[i];
            along += s[i] * d[i];
        }
        for (std::size_t i = 0; i < w.n; ++i) {
            d[i] = square > 0.0 ? d[i] - 2.0 * along / square * s[i] : -d[i];
        }
        beta = next;
        length -= lambda;
        if (step % (10 * w.n) == 0) {
            beta = start;
            d = w.direction(rng);
            length = -tau * std::log(rng.uniform(0.0, 1.0));
        }
    }
    CORA_FAIL(Error::solver_issue, std::string("the billiard walk found no path that ends"));
}


// The walks ---------------------------------------------------------------------------------------

/// Points of a walk in a ball of the radius 1 / sqrt(n) in the set scaled to the unit box.
Vector aux_ball_walk(const SpectraShadow &S, int64_t num_samples, Rng &rng) {
    // the set scaled to the unit box
    const Interval box = S.interval();
    const Vector lo = priv_host(box.inf()), hi = priv_host(box.sup());
    const std::size_t n = lo.size();
    Vector half(n), middle(n), back(n * n, 0.0), scale(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        half[i] = hi[i] > lo[i] ? 0.5 * (hi[i] - lo[i]) : 1.0;
        middle[i] = 0.5 * (hi[i] + lo[i]);
        scale[i * n + i] = 1.0 / half[i];
        back[i * n + i] = half[i];
    }
    const auto size = int64_t(n);
    const Tensor center = Tensor::like(S.c(), middle, {size});
    const SpectraShadow T =
        S.plus(center * -1.0).linear_map(Tensor::like(S.c(), scale, {size, size}));
    const auto [full, basis] = T.is_full_dim_subspace();
    const std::size_t k = std::size_t(basis.size(1));
    const Vector columns = priv_host(basis);
    // from a point of the boundary
    Vector p = priv_support(T, rng.uniform(n, -1.0, 1.0)).x, points;
    for (int64_t s = 0; s < num_samples; ++s) {
        // steps until one ends in the set
        for (int tries = 0;; ++tries) {
            const Vector w = rng.normal(k, 1.0);
            Vector y = p, d(n, 0.0);
            double square = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t l = 0; l < k; ++l) {
                    d[i] += columns[i * k + l] * w[l];
                }
                square += d[i] * d[i];
            }
            // uniform in the ball of radius 1 / sqrt(n)
            const double radius =
                std::pow(rng.uniform(0.0, 1.0), 1.0 / double(n)) / std::sqrt(double(n) * square);
            for (std::size_t i = 0; i < n; ++i) {
                y[i] += radius * d[i];
            }
            if (T.contains(Tensor::like(S.c(), y, {size}), "exact", numerics::kShadowStep).all()) {
                p = y;
                break;
            }
            if (tries == 1000) {
                CORA_FAIL(Error::solver_issue, std::string("the ball walk found no next point"));
            }
        }
        // back to the scale of the set
        for (std::size_t i = 0; i < n; ++i) {
            points.push_back(half[i] * p[i] + middle[i]);
        }
    }
    return points;
}

/// Variables inside the set: the mean of those of the points farthest along the span, both ways.
/// A walk that starts at a vertex would find chords of length 0.
Vector aux_start(const Walk &w) {
    Vector beta(w.m, 0.0);
    for (std::size_t l = 0; l < 2 * w.X.size(); ++l) {
        Vector d = w.X[l / 2];
        for (double &v : d) {
            v = l % 2 == 0 ? v : -v;
        }
        const Vector end = priv_support(w.S, d).beta;
        // the mean of the variables
        for (std::size_t j = 0; j < w.m && j < end.size(); ++j) {
            beta[j] += end[j] / double(2 * w.X.size());
        }
    }
    return beta;
}

/// The points of hit-and-run, of the boundary and of the billiard walk.
Vector aux_walk(const SpectraShadow &S, int64_t num_samples, const std::string &type, Rng &rng) {
    // the walk in the span of the set
    const auto [full, basis] = S.is_full_dim_subspace();
    Walk w{S,  priv_host(S.c()),     priv_host(S.generators()),
           {}, std::size_t(S.dim()), std::size_t(S.num_generators())};
    const Vector columns = priv_host(basis);
    const std::size_t k = std::size_t(basis.size(1));
    for (std::size_t l = 0; l < k; ++l) {
        Vector column(w.n);
        for (std::size_t i = 0; i < w.n; ++i) {
            column[i] = columns[i * k + l];
        }
        w.X.push_back(column);
    }
    // the length of a billiard path is of the size of the set
    double tau = 0.0;
    if (type == "uniform:billiardWalk") {
        const Vector width = priv_host(S.interval().sup() - S.interval().inf());
        tau = *std::max_element(width.begin(), width.end());
    }
    Vector beta = aux_start(w), points;
    for (int64_t s = 0; s < num_samples; ++s) {
        beta = type == "uniform:billiardWalk" ? aux_billiard(w, beta, tau, rng)
                                              : aux_hit_and_run(w, beta, rng);
        const Vector end = type == "extreme" ? w.chord(beta, w.direction(rng)).x : beta;
        const Vector x = w.point(Vector(end.begin(), end.begin() + std::ptrdiff_t(w.m)));
        points.insert(points.end(), x.begin(), x.end());
    }
    return points;
}

/// The points of the type.
Tensor aux_points(const SpectraShadow &S, int64_t num_samples, const std::string &type, Rng &rng) {
    const int64_t n = S.dim();
    const bool walk = type == "standard" || type == "uniform" || type == "uniform:hitAndRun" ||
                      type == "extreme" || type == "uniform:billiardWalk";
    if (!walk && type != "uniform:ballWalk") {
        CORA_FAIL(Error::not_supported, "the random points of the type '" + type +
                                            "' are not supported for "
                                            "SpectraShadow");
    }
    if (num_samples == 0 || S.representsa("emptySet")) {
        return S.c().zeros_like({0, n});
    }
    if (!S.is_bounded()) {
        CORA_FAIL(Error::not_supported,
                  std::string("random points are drawn of bounded spectrahedral shadows only"));
    }
    // a point has no span to walk in
    if (S.representsa("point", numerics::kShadowPoint)) {
        return S.center().expand_dims(0) + S.c().zeros_like({num_samples, n});
    }
    return Tensor::like(
        S.c(), walk ? aux_walk(S, num_samples, type, rng) : aux_ball_walk(S, num_samples, rng),
        {num_samples, n});
}

/// The points, checked to lie in the set.
Tensor aux_checked(const SpectraShadow &S, Tensor points) {
    priv_require_proved(
        [&] { return points.size(0) == 0 || S.contains(points, "exact", kPointsProved).all(); });
    return points;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor SpectraShadow::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. hit and run
    return aux_checked(*this, aux_points(*this, num_samples, "standard", rng));
}

Tensor SpectraShadow::rand_point_type_impl(int64_t num_samples, const std::string &type,
                                           Rng &rng) const {
    // 1. the walk of the type
    return aux_checked(*this, aux_points(*this, num_samples, type, rng));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
