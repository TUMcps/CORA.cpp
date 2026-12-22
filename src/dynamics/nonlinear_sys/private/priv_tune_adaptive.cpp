// priv_tune_adaptive - the formulas that tune the step size and orders of lin-adaptive
//
// The gain of the abstraction error over a change of the step size, the gain that explains the
// error measured at a smaller step size (by bisection), the step size that minimizes the estimated
// size of the sets over the following steps (eq. (49) of [1]) and the orders of the abstraction
// error. All of it is arithmetic on numbers, in a fixed order.
//
// Syntax:
//           double g = priv_varphi_total(varphi, varphi_lim, prev, curr, decr);
//           double dt = priv_optimal_delta_t(mu, red_factor, r_radius, rerr1, dt0, varphi, zeta_p);
//
// Inputs:
//           see the declarations in priv_adaptive.h
//
// Outputs:
//           see the declarations in priv_adaptive.h
//
// See also: priv_lin_reach_adaptive.cpp
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.
//    [2] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.
//    [3] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [4] M. Wetzlinger et al. "Adaptive reachability algorithms for nonlinear systems using
//        abstraction error analysis", Nonlinear Analysis: Hybrid Systems, 2022.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/linReach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x^y for x > 0, as exp(y log x).
double aux_rpow(double x, double y) { return std::exp(y * std::log(x)); }

/// decr^i for any integer i.
double aux_dpow(double decr, int64_t i) {
    return i >= 0 ? priv_pow(decr, int(i)) : 1 / priv_pow(decr, int(-i));
}

/// The norm of the entries of v where the mask holds, the others 0.
double aux_masked_norm(const Vec &v, const std::vector<char> &mask) {
    Vec w(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        w[i] = mask[i] ? v[i] : 0.0;
    }
    return priv_norm_up(w);
}

/// Whether the box [lo, hi] is not the point 0.
bool aux_nonzero(double lo, double hi) { return !(lo <= 0 && 0 <= lo && hi <= 0 && 0 <= hi); }

/// min(a, b) with -1 as Inf.
int aux_opt_min(int a, int b) { return a < 0 ? b : (b < 0 ? a : std::min(a, b)); }


/// The orders of the errors of the dynamics of each dimension: 2 where all dimensions have zero
/// width, 0 where none has, else 0 if a diagonal Hessian entry has width, else the least number of
/// zero-width dimensions among the mixed entries; shifted.
std::vector<int> aux_sigma(const std::vector<char> &zero_width,
                           const std::vector<std::optional<Range>> &H, int64_t n, int64_t d,
                           int shift) {
    const auto entry = [&](int64_t i, int64_t j, int64_t k) {
        const auto &e = H[std::size_t((i * d + j) * d + k)];
        return std::pair<double, double>{e ? e->lo.item() : 0.0, e ? e->hi.item() : 0.0};
    };
    const bool all_zero =
        std::all_of(zero_width.begin(), zero_width.end(), [](char z) { return z; });
    const bool none_zero =
        std::none_of(zero_width.begin(), zero_width.end(), [](char z) { return z; });
    std::vector<int> sigma(static_cast<std::size_t>(n), 0);
    for (int64_t i = 0; i < n; ++i) {
        if (all_zero) {
            sigma[std::size_t(i)] = 2;
        } else if (none_zero) {
            sigma[std::size_t(i)] = 0;
        } else {
            // a nonzero diagonal Hessian entry of a dimension with width gives the order 0
            bool diagonal = false;
            for (int64_t j = 0; j < n; ++j) {
                const auto h = entry(i, j, j);
                diagonal =
                    diagonal || (!zero_width[std::size_t(j)] && aux_nonzero(h.first, h.second));
            }
            // else the least number of zero-width dimensions among the mixed entries
            int best = -1;
            for (int64_t j = 0; j < n && !diagonal; ++j) {
                for (int64_t jj = j + 1; jj < n; ++jj) {
                    const auto p = entry(i, j, jj), q = entry(i, jj, j);
                    if (aux_nonzero(p.first + q.first, p.second + q.second)) {
                        const int count = zero_width[std::size_t(j)] + zero_width[std::size_t(jj)];
                        best = best < 0 ? count : std::min(best, count);
                    }
                }
            }
            sigma[std::size_t(i)] = diagonal ? 0 : (best < 0 ? 2 : best);
        }
        sigma[std::size_t(i)] += shift;
    }
    return sigma;
}

/// The nonzero pattern of the identity.
std::vector<char> aux_identity_pattern(int64_t n) {
    std::vector<char> power(static_cast<std::size_t>(n * n), 0);
    for (int64_t i = 0; i < n; ++i) {
        power[std::size_t(i * n + i)] = 1;
    }
    return power;
}

/// The orders qi once the power p of A is read: the least order of the dimensions it reaches that
/// have an error term (-1 is Inf); whether every dimension has one within the powers read so far.
bool aux_update_orders(std::vector<int> &qi, const std::vector<char> &power,
                       const std::vector<char> &gzero, const std::vector<int> &sigma, int64_t n,
                       int p) {
    bool done = true;
    for (int64_t i = 0; i < n; ++i) {
        int qip = -1;
        for (int64_t j = 0; j < n; ++j) {
            if (!gzero[std::size_t(j)] && power[std::size_t(i * n + j)]) {
                qip = aux_opt_min(qip, sigma[std::size_t(j)]);
            }
        }
        qi[std::size_t(i)] = aux_opt_min(qi[std::size_t(i)], qip < 0 ? -1 : qip + p);
        done = done && qi[std::size_t(i)] >= 0 && qi[std::size_t(i)] < p + 1;
    }
    return done;
}

/// The next power: any k with power(i, k) and A(k, j) nonzero.
std::vector<char> aux_next_power(const std::vector<char> &power, const Vec &a, int64_t n) {
    std::vector<char> next(static_cast<std::size_t>(n * n), 0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t k = 0; k < n; ++k) {
                if (power[std::size_t(i * n + k)] && a[std::size_t(k * n + j)] != 0) {
                    next[std::size_t(i * n + j)] = 1;
                }
            }
        }
    }
    return next;
}

/// The dimensions with zero width, and whether they differ from those of the state.
std::pair<std::vector<char>, bool> aux_zero_width(const Vec &row_sums, const OrdersState &st) {
    std::vector<char> zw(row_sums.size());
    bool changed = false;
    for (std::size_t i = 0; i < zw.size(); ++i) {
        zw[i] = row_sums[i] <= numerics::kZeroWidth;
        changed = changed || zw[i] != st.zero_width[i];
    }
    return {std::move(zw), changed};
}

/// The least order of the dimensions with an error (the orders that are not negative), 0 if none.
int aux_least_order(const std::vector<int> &orders) {
    int minorder = -1;
    for (const int q : orders) {
        if (q >= 0) {
            minorder = minorder < 0 ? q : std::min(minorder, q);
        }
    }
    return std::max(minorder, 0);
}

/// The gains of the scalings 1 .. low (the reciprocals of -1 .. low if the step shrinks): the
/// interpolation between the gain varphi and its limit, the last one corrected.
Vec aux_gains(double varphi, double varphi_lim, double prev, double curr, double decr,
              double scalings, bool growing) {
    const double eps10 = numerics::kScalingSlack;
    // the gain after i scalings, and the correction of the last one
    const auto interp = [&](int64_t i) {
        return varphi + (varphi_lim - varphi) * ((curr - aux_dpow(decr, i) * curr) / curr);
    };
    const auto correct = [&](double last, int64_t low, int64_t high) {
        return last + (1 - last) * ((prev - curr * aux_dpow(decr, high)) /
                                    (curr * (aux_dpow(decr, low) - aux_dpow(decr, high))));
    };
    Vec gains{varphi};
    int64_t low;
    if (growing) {
        low = int64_t(std::floor(scalings + eps10));
        for (int64_t i = 1; i <= low; ++i) {
            gains.push_back(interp(i));
        }
        gains.back() = correct(gains.back(), low, low + 1);
    } else {
        low = int64_t(std::ceil(scalings - eps10));
        for (int64_t i = 1; i <= -low; ++i) {
            gains.push_back(interp(-i));
        }
        gains.back() = correct(gains.back(), low, low - 1);
    }
    return gains;
}

/// The bisection on [0, lim]: the mid gain whose total is within the tolerances of rhs.
double aux_bisection(double rhs, double lim, double horizon, double deltat, double decr, int fuel) {
    double low = 0, up = lim, prev = 0;
    for (int count = 0; count < fuel; ++count) {
        const double mid = low + 0.5 * (up - low);
        const double residual = priv_varphi_total(mid, lim, deltat, horizon, decr) - rhs;
        if (!(numerics::kGainResidual <= std::abs(residual)) ||
            (count > 0 && !(numerics::kGainStep <= std::abs(mid - prev)))) {
            return mid;
        }
        if (!(0 <= residual)) {
            low = mid;
        } else {
            up = mid;
        }
        prev = mid;
    }
    return low;
}

/// The estimated size of the sets over the following steps at the candidate j (eq. (49)).
struct Objective {
    double mu, r_radius, rerr1, deltat, varphimin, zeta_p, zeta_z, a, varphi_h, deltat0;

    double deltats(int j) const { return deltat * priv_pow(mu, j); }

    double operator()(int j) const {
        const double k = 1 / priv_pow(mu, j);
        const int floork = int(std::floor(k));
        // the product of the gains over the first j + 1 scalings
        double varphiprod = 1;
        for (int i = 0; i <= j; ++i) {
            varphiprod =
                varphiprod * ((varphimin + ((deltat0 - deltats(i)) / deltat0) * varphi_h) / mu);
        }
        // all but the last of the scalings, as a sum from the first to the last
        double all_but_last = 0;
        for (int i = 0; i < floork; ++i) {
            const double ii = double(i + 1);
            all_but_last = all_but_last + aux_rpow(a, (k + 1) - ii) * aux_rpow(zeta_p, 1 - ii / k);
        }
        return (r_radius * aux_rpow(a, k)) * zeta_p +
               ((rerr1 / k) * varphiprod) *
                   (all_but_last + aux_rpow(1 + zeta_z, k - double(j)) * (k - double(floork)));
    }
};

/// The first candidate j <= kprimemax with the least objective.
int aux_best_candidate(const Objective &objective, int kprimemax) {
    int best = 0;
    double best_value = objective(0);
    for (int j = 0; j <= kprimemax; ++j) {
        const double o = objective(j);
        if (!(best_value <= o)) {
            best = j;
            best_value = o;
        }
    }
    return best;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The sums and powers -----------------------------------------------------------------------------

double priv_sum_up(const Vec &v) {
    // 1. the sum starts at 0
    double sum = 0;
    // 2. the terms added from the last to the first
    for (std::size_t i = v.size(); i-- > 0;) {
        sum = v[i] + sum;
    }
    // 3. the sum
    return sum;
}

double priv_norm_up(const Vec &v) {
    // 1. the sum of squares starts at 0
    double sum = 0;
    // 2. each square is rounded before it is added (no fused multiply-add, see CMakeLists.txt)
    for (std::size_t i = v.size(); i-- > 0;) {
        sum = std::abs(v[i]) * std::abs(v[i]) + sum;
    }
    // 3. the root of the sum of squares
    return std::sqrt(sum);
}

double priv_pow(double x, int k) {
    // 1. the power starts at 1
    double power = 1;
    // 2. one product per power
    for (int i = 0; i < k; ++i) {
        power = power * x;
    }
    // 3. the power
    return power;
}


// The step ----------------------------------------------------------------------------------------

bool priv_within_tol(double a, double b, double tol) {
    // 1. the distance
    const double d = std::abs(a - b);
    // 2. absolute or relative to the smaller one
    return d <= tol || d / std::min(std::abs(a), std::abs(b)) <= tol;
}

double priv_max_ratio(const std::vector<char> &mask, const Vec &num, const Vec &den) {
    // 1. the largest ratio starts at 0
    double best = 0;
    // 2. the ratio of every entry in the mask
    for (std::size_t i = 0; i < num.size(); ++i) {
        const double r = mask[i] && !(num[i] <= 0 && den[i] <= 0) ? num[i] / den[i] : 0.0;
        best = i == 0 ? r : std::max(best, r);
    }
    // 3. the ratio
    return best;
}

void priv_update_orders(const NonlinearSys &sys, const std::optional<Zonotope> &U,
                        const Tensor &like, const Vec &row_sums, bool veryfirststep,
                        const Tensor &A, const Vec &xs, const std::vector<char> &gzero, int shift,
                        OrdersState &st) {
    // 1. a dimension has zero width where its generators sum to almost nothing
    auto [zw, changed] = aux_zero_width(row_sums, st);
    // 2. nothing to update after the first step if the dimensions with width stay the same
    if (!(veryfirststep || changed)) {
        return;
    }
    // 3. the Hessian at the linearization point gives the orders of the error terms
    const int64_t n = sys.dim(), m = sys.input_dim();
    const Vec us = m > 0 ? U->center().expand_dims(-1).data() : Vec{};
    const auto H = priv_hessian_enclosure(sys, Range(priv_column(like, xs)),
                                          m > 0 ? std::optional<Range>(Range(priv_column(like, us)))
                                                : std::nullopt);
    // 4. the dimensions and their orders
    st.zero_width = zw;
    st.orders = priv_adaptive_orders(A, zw, gzero, H, n, m, 100, shift);
    // 5. the least order of the dimensions with an error
    st.minorder = aux_least_order(st.orders);
}

double priv_zeta_p(const Tensor &A, double time_step) {
    // 1. the matrix on the host, and its size
    const Vec a = A.data();
    const int64_t n = std::lround(std::sqrt(double(a.size())));
    // 2. the diagonal of A
    Vec diag(static_cast<std::size_t>(n));
    // 3. the diagonal of A times the step size
    for (int64_t i = 0; i < n; ++i) {
        diag[std::size_t(i)] = a[std::size_t(i * n + i)] * time_step;
    }
    // 4. the exponential of its sum
    return std::exp(priv_sum_up(diag));
}


// The gain ----------------------------------------------------------------------------------------

double priv_varphi_total(double varphi, double varphi_lim, double prev, double curr, double decr) {
    // 1. the number of scalings from the step size prev to curr
    const double scalings = std::log(prev / curr) / std::log(decr);
    // 2. the step size grows, or shrinks
    const bool growing = !(scalings <= 0);
    // 3. the gains of the scalings, the last one corrected
    const Vec gains = aux_gains(varphi, varphi_lim, prev, curr, decr, scalings, growing);
    // 4. the product starts at 1
    double product = 1;
    // 5. the product of the gains, or of their reciprocals
    for (const double g : gains) {
        product = product * (growing ? g : 1 / g);
    }
    // 6. the total gain
    return product;
}

double priv_varphi_est(double horizon, double deltat, const Vec &abstrerr_h, const Vec &abstrerr,
                       double decr, const std::vector<char> &mask, int minorder, int fuel) {
    // 1. the errors of the first run and of the other, in the mask
    const double rerr1 = aux_masked_norm(abstrerr_h, mask), rerrk = aux_masked_norm(abstrerr, mask);
    // 2. the gain to explain, and the limit of the gain
    const double rhs = rerrk / rerr1, lim = priv_pow(decr, minorder + 1);
    // 3. the gain whose total is within the tolerances of rhs, by bisection
    return aux_bisection(rhs, lim, horizon, deltat, decr, fuel);
}


// The step size -----------------------------------------------------------------------------------

double priv_optimal_delta_t(double mu, double red_factor, double r_radius, double rerr1,
                            double deltat, double varphimin, double zeta_p,
                            std::optional<double> d_h_used) {
    // 1. the share of the reduction that the sets give up
    const double zeta_z = d_h_used ? red_factor * *d_h_used : 0.5 * red_factor;
    // 2. the number of candidates
    const int kprimemax = int(std::ceil(-std::log(100.0) / std::log(mu)));
    // 3. the constants of the objective
    const double varphi_h = mu - varphimin, deltat0 = deltat * priv_pow(mu, 0);
    const double a = 1 + (zeta_z + zeta_z);
    // 4. the estimated size of the sets over the following steps for each candidate
    const Objective objective{mu,     r_radius, rerr1, deltat,   varphimin,
                              zeta_p, zeta_z,   a,     varphi_h, deltat0};
    // 5. the candidate with the least size
    const int best = aux_best_candidate(objective, kprimemax);
    // 6. its step size
    return objective.deltats(best);
}


// The orders --------------------------------------------------------------------------------------

std::vector<int> priv_adaptive_orders(const Tensor &A, const std::vector<char> &zero_width,
                                      const std::vector<char> &gzero,
                                      const std::vector<std::optional<Range>> &H, int64_t n,
                                      int64_t m, int fuel, int shift) {
    // 1. the matrix on the host
    const Vec a = A.data();
    // 2. the order of the error of the dynamics of each dimension
    const std::vector<int> sigma = aux_sigma(zero_width, H, n, n + m, shift);
    // 3. the loop over the powers of A, as nonzero patterns: the identity first
    std::vector<char> power = aux_identity_pattern(n);
    // 4. qi stays Inf (-1) until a power of A reaches a dimension with an error term
    std::vector<int> qi(static_cast<std::size_t>(n), -1);
    // 5. one power per pass, until every dimension has an order
    for (int p = 0; p < fuel; ++p) {
        // a. the orders with the power p
        const bool done = aux_update_orders(qi, power, gzero, sigma, n, p);
        // b. every dimension has one
        if (done) {
            return qi;
        }
        // c. the next power
        power = aux_next_power(power, a, n);
    }
    // 6. the orders after the fuel is spent
    return qi;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
