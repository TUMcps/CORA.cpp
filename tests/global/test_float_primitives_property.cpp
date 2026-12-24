// test_float_primitives_property - the rounded scalars and boxes against exact arithmetic
//
// The float layer of CORALean's MatExp computes at nearest. On seeded random inputs, every scalar
// agrees with long-double arithmetic to the rounding error of its chain of operations, the box
// operations enclose the exact products of sampled members, the host intervals enclose the exact
// result of every operation on sampled points, and the sums, maxima and halving of CORALean's
// definitions are the exact ones up to the rounding of their order.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/float_primitives
// PROPERTY: coracpp/global/scalar_interval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "global/directed_rounding.h"
#include "global/scalar_interval.h"
#include "testing.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using cora::detail::ScalarInterval;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kEps = DBL_EPSILON;

/// Whether the double x is within `units` machine epsilons (relative) of the long double exact.
bool near(double x, long double exact, double units) {
    return std::abs((long double)(x)-exact) <= (long double)(units * kEps) * std::abs(exact);
}

/// A random matrix of entries in [-1, 1], row-major (n, n).
DenseMat random_dense(Rng &rng, std::size_t n) { return rng.uniform(n * n, -1.0, 1.0); }

/// k! and a^k, the rounded scalars, against the exact products in long double.
void factorial_and_power(Rng &rng) {
    long double exact = 1;
    for (int k = 0; k <= 24; ++k) {
        if (k > 0) {
            exact *= k;
        }
        // k! is exact in a double up to 22!, and within k roundings after
        check(near(priv_float_factorial(k), exact, k < 23 ? 0.0 : double(k)),
              "k! at " + std::to_string(k));
    }
    for (int i = 0; i < 40; ++i) {
        const double a = rng.uniform(0.05, 3.0);
        const int k = i % 13;
        check(near(priv_float_power(k, a), powl(a, k), double(k)),
              "a^k at k = " + std::to_string(k));
    }
}

/// The Taylor coefficient bounds, the remainder bound and the correction coefficients.
void taylor_scalars(Rng &rng) {
    for (int i = 0; i < 60; ++i) {
        const double r = rng.uniform(-2.0, 2.0);
        const int k = 1 + i % 10;
        long double fact = 1;
        for (int j = 2; j <= k; ++j) {
            fact *= j;
        }
        const long double exact = powl(r, k) / fact;
        const auto [lo, hi] = priv_float_taylor_coeff(r, k);
        // the bounds are ordered and enclose r^k / k! up to the rounding of the quotient
        check(lo <= hi + 1e-300,
              "taylor coefficient bounds are ordered at k = " + std::to_string(k));
        check(near(lo, exact, 3.0 * k) && near(hi, exact, 3.0 * k),
              "taylor coefficient r^k / k! at k = " + std::to_string(k));
        const double nrm = rng.uniform(0.0, 2.0);
        const int eta = 1 + i % 9;
        long double f1 = 1;
        for (int j = 2; j <= eta + 1; ++j) {
            f1 *= j;
        }
        check(near(priv_float_remainder_bound(nrm, eta), 2.0L * powl(nrm, eta + 1) / f1,
                   3.0 * eta + 4),
              "remainder bound 2 nrm^(eta+1) / (eta+1)! at eta = " + std::to_string(eta));
    }
    for (int i = 1; i <= 1100; ++i) {
        const long double q = (long double)(i - 1) / i;
        check(near(priv_float_corr_coeff_low(i), -(q * q), 4.0) ||
                  (i == 1 && priv_float_corr_coeff_low(i) == 0.0),
              "corr coefficient -(q q) at " + std::to_string(i));
        const double tight = priv_float_corr_coeff_low_tight(i);
        // the larger of two lower bounds is at least each of them
        check(tight >= priv_float_corr_coeff_low(i),
              "tight bound is at least -(q q) at " + std::to_string(i));
        if (i >= 2 && i <= 1024) {
            // CORA's i^(-i/(i-1)) - i^(-1/(i-1)), where it is above -(q q)
            const long double cora_coeff =
                powl(i, -(long double)(i) / (i - 1)) - powl(i, -1.0L / (i - 1));
            check(std::abs((long double)(tight)-std::max(cora_coeff, -(q * q))) < 1e-14L,
                  "tight bound is CORA's coefficient at " + std::to_string(i));
        }
    }
}

/// The interval matrix operations: the norm bound, the scaling and the symmetric box.
void interval_matrix_scalars(Rng &rng) {
    const int64_t m = 4, n = 5;
    for (int rep = 0; rep < 20; ++rep) {
        std::vector<double> mid = rng.uniform(size_t(m * n), -2.0, 2.0),
                            rad = rng.uniform(size_t(m * n), 0.0, 0.5), lo(mid), hi(mid);
        for (size_t e = 0; e < mid.size(); ++e) {
            lo[e] -= rad[e];
            hi[e] += rad[e];
        }
        const sets::Interval M =
            sets::Interval::matrix(Tensor::from_data(lo, {m, n}), Tensor::from_data(hi, {m, n}));
        // the norm is the largest row sum of the magnitudes
        long double best = 0;
        for (int64_t i = 0; i < m; ++i) {
            long double sum = 0;
            for (int64_t j = 0; j < n; ++j) {
                sum += std::max(std::abs(lo[size_t(i * n + j)]), std::abs(hi[size_t(i * n + j)]));
            }
            best = std::max(best, sum);
        }
        check(near(priv_float_norm_upper_bound(M), best, double(n)),
              "norm bound is the largest row sum");
        // the scaled box contains c x for every number c in [a, b] and member x
        const double a = rng.uniform(-1.0, 0.5), b = a + rng.uniform(0.0, 1.0);
        const sets::Interval S = priv_float_smul(M, a, b);
        const std::vector<double> s_lo = S.inf().data(), s_hi = S.sup().data();
        bool inside = true;
        for (int s = 0; s < 10; ++s) {
            const double c = rng.uniform(a, b);
            for (size_t e = 0; e < mid.size(); ++e) {
                const double x = rng.uniform(lo[e], hi[e]) + 0.0 * c, y = c * x;
                inside = inside && y >= s_lo[e] - 1e-15 && y <= s_hi[e] + 1e-15;
            }
        }
        check(inside, "the scaled box contains the products of its members");
        const double w = rng.uniform(0.0, 2.0);
        const sets::Interval Sym = priv_float_symmetric(M.inf(), w);
        check(Sym.inf().min().item() == -w && Sym.sup().max().item() == w &&
                  Sym.inf().max().item() == -w && Sym.sup().min().item() == w,
              "the symmetric box has every entry [-w, w]");
    }
}

/// The dense matrices: products against long double, the identity, the scaling and the norm.
void dense_matrices(Rng &rng) {
    for (const std::size_t n : {1, 3, 6}) {
        const DenseMat L = random_dense(rng, n), R = random_dense(rng, n),
                       I = priv_float_dense_identity(n);
        const DenseMat P = priv_float_dense_matmul(L, R, n);
        const DenseMat LI = priv_float_dense_matmul(L, I, n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                long double exact = 0, mag = 0;
                for (std::size_t k = 0; k < n; ++k) {
                    exact += (long double)(L[i * n + k]) * R[k * n + j];
                    mag += std::abs((long double)(L[i * n + k]) * R[k * n + j]);
                }
                check(std::abs((long double)(P[i * n + j]) - exact) <= 2 * n * kEps * mag + 1e-300L,
                      "dense product against long double at n = " + std::to_string(n));
                check(LI[i * n + j] == L[i * n + j], "the identity is neutral");
            }
        }
        // c M is entry-wise c M, and the norm is the largest row sum of the magnitudes
        const double c = rng.uniform(-2.0, 2.0);
        const DenseMat scaled = priv_float_dense_scale(c, L);
        long double best = 0;
        for (std::size_t i = 0; i < n; ++i) {
            long double row = 0;
            for (std::size_t j = 0; j < n; ++j) {
                check(scaled[i * n + j] == c * L[i * n + j], "scaling is entry-wise");
                row += std::abs(L[i * n + j]);
            }
            best = std::max(best, row);
        }
        check(near(priv_float_dense_norm(L, n), best, double(n)),
              "dense norm is the largest row sum");
        // the box of c M for c in [a, b] holds c M, and the interval product holds the products
        const auto [bl, bh] =
            priv_float_dense_box_scale(std::min(c, c + 0.5), std::max(c, c + 0.5), L);
        bool held = true;
        for (std::size_t e = 0; e < L.size(); ++e) {
            const double x = (c + 0.25) * L[e];
            held = held && x >= bl[e] - 1e-15 && x <= bh[e] + 1e-15;
        }
        check(held, "the box scale holds the scaled matrix");
        DenseMat Llo(L), Lhi(L), Rlo(R), Rhi(R);
        for (std::size_t e = 0; e < L.size(); ++e) {
            Llo[e] -= 0.1;
            Lhi[e] += 0.1;
            Rlo[e] -= 0.1;
            Rhi[e] += 0.1;
        }
        const auto [pl, ph] = priv_float_interval_matmul(Llo, Lhi, Rlo, Rhi, n);
        bool enclosed = true;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                enclosed = enclosed && P[i * n + j] >= pl[i * n + j] - 1e-12 &&
                           P[i * n + j] <= ph[i * n + j] + 1e-12;
            }
        }
        check(enclosed, "the interval product encloses the product of its midpoints");
        // 2^-s dt by s halvings is exact
        const double dt = rng.uniform(0.01, 3.0);
        check(priv_float_halved(dt, 7) == std::ldexp(dt, -7), "halving is exact");
    }
}

/// The hull of two zonotopes: it holds the convex combinations of matching points.
void linear_combination(Rng &rng) {
    const int64_t n = 3;
    for (int rep = 0; rep < 6; ++rep) {
        const sets::Zonotope Z1 = sets::Zonotope::generate_random(rng, n, std::nullopt, 4),
                             Z2 = sets::Zonotope::generate_random(rng, n, std::nullopt, 4);
        const sets::Zonotope H = priv_lin_comb(Z1, Z2);
        // the points of both at matching factors
        const std::vector<double> c1 = Z1.center().data(), c2 = Z2.center().data(),
                                  g1 = Z1.generators().data(), g2 = Z2.generators().data();
        bool inside = true;
        for (int s = 0; s < 20; ++s) {
            const std::vector<double> beta = rng.uniform(4, -1.0, 1.0),
                                      d = test::random_direction(rng, int(n));
            const double lambda = rng.uniform(0.0, 1.0);
            // the point of the segment between them, along d
            double along = 0;
            for (int64_t r = 0; r < n; ++r) {
                double p1 = c1[size_t(r)], p2 = c2[size_t(r)];
                for (size_t g = 0; g < 4; ++g) {
                    p1 += beta[g] * g1[g * size_t(n) + size_t(r)];
                    p2 += beta[g] * g2[g * size_t(n) + size_t(r)];
                }
                along += d[size_t(r)] * ((1 - lambda) * p1 + lambda * p2);
            }
            inside = inside && test::support(H, d) >= along - 1e-12;
        }
        check(inside, "the hull holds the segments between matching points");
    }
}

/// The host interval arithmetic encloses the exact result at every sampled point.
void scalar_intervals(Rng &rng) {
    for (int rep = 0; rep < 200; ++rep) {
        const double a0 = rng.uniform(-3.0, 3.0), b0 = rng.uniform(-3.0, 3.0);
        const ScalarInterval a{a0, a0 + rng.uniform(0.0, 2.0)}, b{b0, b0 + rng.uniform(0.0, 2.0)};
        const double x = rng.uniform(a.lo, a.hi), y = rng.uniform(b.lo, b.hi);
        const auto in = [](const ScalarInterval &I, double v) { return I.lo <= v && v <= I.hi; };
        check(in(a + b, x + y) && in(a - b, x - y) && in(-a, -x),
              "sum, difference, negation enclose");
        check(in(cora::detail::times(a, b), x * y) && in(cora::detail::times_zero_inf(a, b), x * y),
              "the products enclose");
        check(in(cora::detail::square(a), x * x), "the square encloses");
        // a root or a logarithm, widened by one ulp, holds the long-double value
        const ScalarInterval pos{std::abs(a0) + 0.1, std::abs(a0) + 0.2 + (a.hi - a.lo)};
        const ScalarInterval root = cora::detail::widen({std::sqrt(pos.lo), std::sqrt(pos.hi)});
        const double z = rng.uniform(pos.lo, pos.hi);
        check(root.lo <= (double)sqrtl(z) && (double)sqrtl(z) <= root.hi,
              "the widened root encloses");
        const ScalarInterval lg = cora::detail::widen({std::log(pos.lo), std::log(pos.hi)});
        check(lg.lo <= (double)logl(z) && (double)logl(z) <= lg.hi,
              "the widened logarithm encloses");
        // the meet holds exactly the common points
        const ScalarInterval m = cora::detail::meet(a, b);
        check(m.empty() == (std::max(a.lo, b.lo) > std::min(a.hi, b.hi)),
              "the meet is empty iff disjoint");
        check(in(a, x) == (in(m, x) || !in(b, x)), "the meet keeps the points of both");
    }
    // 0 * Inf: the IEEE product is NaN there, the matrix product's is 0
    const ScalarInterval zero{0, 0}, inf{1, std::numeric_limits<double>::infinity()};
    check(cora::detail::times_zero_inf(zero, inf).lo == 0 &&
              cora::detail::times_zero_inf(zero, inf).hi == 0,
          "an exact zero times an infinite bound is 0");
}

/// CORALean's absolute, maximum, minimum, half and the sum: the exact ones up to their order.
void lean_primitives(Rng &rng) {
    for (int rep = 0; rep < 100; ++rep) {
        const double a = rng.uniform(-5.0, 5.0), b = rng.uniform(-5.0, 5.0);
        check(lean_absolute(a) == std::abs(a) && lean_maximum(a, b) == std::max(a, b) &&
                  lean_minimum(a, b) == std::min(a, b),
              "absolute, maximum and minimum are exact");
        check(lean_half(a) * 2.0 == a, "half is exact on normal numbers");
        // a sum of n numbers against long double
        const int64_t n = 1 + rep % 17;
        const std::vector<double> v = rng.uniform(size_t(n), -4.0, 4.0);
        long double exact = 0, mag = 0;
        double top = v[0];
        for (const double t : v) {
            exact += t;
            mag += std::abs(t);
            top = std::max(top, t);
        }
        const double sum = lean_sum(n, [&](int64_t i) { return v[size_t(i)]; });
        check(std::abs((long double)(sum)-exact) <= n * kEps * mag,
              "the sum is within n roundings");
        check(lean_max_over(n, [&](int64_t i) { return v[size_t(i)]; }) == top,
              "maximumOver is the maximum");
    }
    // the edge cases
    check(lean_max_over(0, [](int64_t) { return 1.0; }) == 0.0, "maximumOver of nothing is 0");
    check(std::isnan(lean_half(DBL_MIN * 0.5)) &&
              std::isnan(lean_half(std::numeric_limits<double>::infinity())),
          "half is NaN where the result is not normal");
    check(std::isnan(lean_maximum(1.0, std::nan(""))) &&
              std::isnan(lean_minimum(std::nan(""), 1.0)),
          "NaN stays");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(16);
    factorial_and_power(rng);
    taylor_scalars(rng);
    interval_matrix_scalars(rng);
    dense_matrices(rng);
    linear_combination(rng);
    scalar_intervals(rng);
    lean_primitives(rng);
    return test::finish("float primitives property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
