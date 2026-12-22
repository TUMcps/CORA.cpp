// priv_verify_krylov - the sound support bounds of the Krylov verification, step by step
//
// Every rounded operation runs at nearest and in a fixed order: sums nested to the right (from the
// last term), the maximum over the elements from the last, and the corner products of an interval
// product rounded down and up. A departure from the Lean bounds: where a bound or the input's
// integral overflows, there is no bound; Lean's definition returns the -inf or NaN.
//
// Syntax:
//           VerifyKrylovStepper s(vectors, windows, ratio, dt);
//           auto b = s.next();
//
// Inputs:
//           vectors - the initial set and the input in the state space
//           windows - the restart windows of the direction
//           ratio - steps per step of the windows
//           dt - step size
//
// Outputs:
//           b - the bound over the next step, finite; none if there is no finite one
//
// See also: priv_verify_krylov.h, priv_verify_ra_krylov.cpp

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the float computation of the sound Krylov support bounds
// CORA.cpp: coracpp/linearSys/verify_krylov
// CORALean: ContDynamics/LinearSys/Operations/VerifyKrylovBoundsFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_krylov.h"
#include "cora/global/threads.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// Interval.mulLo: the least corner product of [a, b] and [c, d].
double aux_mul_lo(double a, double b, double c, double d) {
    return lean_minimum(lean_minimum(a * c, a * d), lean_minimum(b * c, b * d));
}

/// step_verifyKrylovMagFloat of a point row: sum_l |R_l| r_l.
double aux_mag(const Vec &R, const Vec &r) {
    return lean_sum(int64_t(R.size()), [&](int64_t l) {
        const double a = lean_absolute(R[l]);
        return lean_maximum(a, a) * r[l];
    });
}

/// step_verifyKrylovRowFloat: W_v = nu v' V, a point row at nearest. Each entry is summed from
/// the last index; the sums of all entries run together (the same order each), and a zero term is
/// skipped (a sum from +0 is never -0, so it changes no bit).
Vec aux_row(const KrylovWindow &W, const Vec &v) {
    const int64_t k = W.order, n = int64_t(v.size());
    Vec acc(static_cast<size_t>(k), 0.0);
    for (int64_t r = n - 1; r >= 0; --r) {
        const double x = v[size_t(r)];
        if (x == 0.0) {
            continue;
        }
        const double *Vr = &W.V_host[size_t(r * k)];
        for (int64_t l = 0; l < k; ++l) {
            acc[size_t(l)] = x * Vr[l] + acc[size_t(l)];
        }
    }
    for (int64_t l = 0; l < k; ++l) {
        acc[size_t(l)] = aux_mul_lo(W.norm, W.norm, acc[size_t(l)], acc[size_t(l)]);
    }
    return acc;
}


// The constants of a window -----------------------------------------------------------------------

/// The row bounds g_l >= sum_m |F_lm| s_m of [F] against the scales s.
Vec aux_row_bounds(const Vec &F_lo, const Vec &F_hi, const Vec &s, int64_t k) {
    Vec g(size_t(k), 0.0);
    for (int64_t l = 0; l < k; ++l) {
        g[size_t(l)] = lean_sum(k, [&](int64_t j) {
            const double a = lean_absolute(F_lo[size_t(l * k + j)]);
            const double b = lean_absolute(F_hi[size_t(l * k + j)]);
            return lean_maximum(a, b) * s[j];
        });
    }
    return g;
}

/// Whether every scale is positive (NaN is not).
bool aux_positive(const Vec &s) {
    return std::all_of(s.begin(), s.end(), [](double x) { return 0.0 < x; });
}

/// The window's constants from the ball (D, r) and [F]: D, r, ||S^-1 D S||, [F] and its row
/// bounds g against the scales out.s.
VerifyKrylovSetup aux_constants(const VerifyExpBall &ball, const VerifyCorrection &F, int64_t k,
                                VerifyKrylovSetup out) {
    out.D = ball.D.data();
    out.r_d = ball.r;
    out.n_d =
        lean_maximum(0.0, lean_max_over(k, [&](int64_t l) {
                         return lean_sum(k, [&](int64_t j) {
                             return (lean_absolute(out.D[size_t(l * k + j)]) * out.s[j]) / out.s[l];
                         });
                     }));
    out.F_lo = F.inf;
    out.F_hi = F.sup;
    out.g = aux_row_bounds(out.F_lo, out.F_hi, out.s, k);
    return out;
}

/// The rows of the vectors [c, G, uc, GU] of the window: W_v of each.
std::vector<Vec> aux_window_rows(const KrylovWindow &W, const VerifyKrylovVectors &v, int64_t k) {
    const size_t m = v.G.size(), nr = m + 2 + v.GU.size();
    std::vector<Vec> rows(nr, Vec());
    [[maybe_unused]] const int threads =
        threads_for(int64_t(nr), static_cast<long long>(nr) * k * int64_t(v.c.size()) / 256);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 16) if (threads > 1)
    for (int64_t r = 0; r < int64_t(nr); ++r) {
        const auto i = size_t(r);
        const Vec &x = i == 0 ? v.c : i <= m ? v.G[i - 1] : i == m + 1 ? v.uc : v.GU[i - m - 2];
        rows[i] = aux_row(W, x);
    }
    return rows;
}

/// The magnitudes of the rows against s and g, and the rows at y = e_1.
void aux_magnitudes(const std::vector<Vec> &rows, const Vec &s, const Vec &g, int64_t k, Vec &mag_s,
                    Vec &mag_g, Vec &at_y) {
    const size_t nr = rows.size();
    mag_s.resize(nr);
    mag_g.resize(nr);
    at_y.resize(nr);
    for (size_t r = 0; r < nr; ++r) {
        mag_s[r] = aux_mag(rows[r], s);
        mag_g[r] = aux_mag(rows[r], g);
        // at y = e_1: R_0 1 + R_l 0 for the others, summed from the last
        at_y[r] = lean_sum(k, [&](int64_t l) { return rows[r][l] * (l == 0 ? 1.0 : 0.0); });
    }
}

/// [F] y: the corners of [F_lj] y_j are F_lo y_j and F_hi y_j (a point y at nearest), each summed
/// from the last index.
void aux_correction_times_y(const VerifyKrylovSetup &set, const Vec &y, Vec &fy_lo, Vec &fy_hi) {
    const int64_t k = int64_t(y.size());
    fy_lo.resize(size_t(k));
    fy_hi.resize(size_t(k));
    for (int64_t l = 0; l < k; ++l) {
        double lo = 0.0, hi = 0.0;
        for (int64_t j = k - 1; j >= 0; --j) {
            const double a = set.F_lo[size_t(l * k + j)] * y[j],
                         b = set.F_hi[size_t(l * k + j)] * y[j];
            lo = lean_minimum(a, b) + lo;
            hi = lean_maximum(a, b) + hi;
        }
        fy_lo[size_t(l)] = lo;
        fy_hi[size_t(l)] = hi;
    }
}

/// y_{i+1} = D y_i (in y2) and its error E_{i+1}, and [F] y_i (in fy_lo, fy_hi); the error
/// returned.
double aux_propagate(const VerifyKrylovSetup &set, const Vec &y, double E, Vec &y2, Vec &fy_lo,
                     Vec &fy_hi) {
    const int64_t k = int64_t(y.size());
    y2.resize(size_t(k));
    for (int64_t l = 0; l < k; ++l) {
        y2[size_t(l)] = lean_sum(k, [&](int64_t j) { return set.D[size_t(l * k + j)] * y[j]; });
    }
    const double ym =
        lean_max_over(k, [&](int64_t l) { return lean_absolute(y[size_t(l)]) / set.s[l]; });
    const double gap = lean_max_over(k, [&](int64_t l) { return (y2[l] - y2[l]) / set.s[l]; });
    const double E2 = lean_maximum(E, ((set.n_d + set.r_d) * E + set.r_d * ym) + gap);
    aux_correction_times_y(set, y, fy_lo, fy_hi);
    return E2;
}

/// The term of the row R on the step (step_verifyKrylovTermFloat; a point row at nearest): R
/// y_{i+1} (returned in at_y2) and the ends of R [F] y_i, each summed from the last index.
double aux_term(const Vec &R, const Vec &y2, const Vec &fy_lo, const Vec &fy_hi, double at_y,
                double mag_s, double mag_g, double E, double E2, bool signed_term, double &at_y2) {
    const int64_t k = int64_t(R.size());
    double c_y2 = 0.0, k_lo = 0.0, k_hi = 0.0;
    for (int64_t l = k - 1; l >= 0; --l) {
        const double x = R[size_t(l)];
        const double a = x * fy_lo[size_t(l)], b = x * fy_hi[size_t(l)];
        c_y2 = x * y2[size_t(l)] + c_y2;
        k_lo = lean_minimum(a, b) + k_lo;
        k_hi = lean_maximum(a, b) + k_hi;
    }
    at_y2 = c_y2;
    const double lo = lean_minimum(at_y, at_y2) + k_lo;
    const double hi = lean_maximum(at_y, at_y2) + k_hi;
    const double ext = mag_s * E2 + mag_g * E;
    return (signed_term ? hi : lean_maximum(lean_absolute(lo), lean_absolute(hi))) + ext;
}

/// The bounds of the next N steps of the stepper, empty if a window is missing.
std::optional<std::vector<double>> aux_steps(VerifyKrylovStepper &stepper, int64_t N) {
    std::vector<double> out;
    out.reserve(size_t(N));
    for (int64_t j = 0; j < N; ++j) {
        const std::optional<double> b = stepper.next();
        if (!b) {
            return std::nullopt;
        }
        out.push_back(*b);
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The vectors -------------------------------------------------------------------------------------

VerifyKrylovVectors priv_verify_krylov_vectors(Vec c, std::vector<Vec> G, Vec uc,
                                               std::vector<Vec> GU) {
    // 1. the vectors
    VerifyKrylovVectors out{std::move(c), std::move(uc), std::move(G), std::move(GU), 0, 0};
    // 2. the norm of a vector and of the columns of a matrix: |x| + sum |col_j|
    auto norms = [](const Vec &x, const std::vector<Vec> &cols) {
        return priv_krylov_norm_up(x) + lean_sum(int64_t(cols.size()), [&](int64_t j) {
                   return priv_krylov_norm_up(cols[size_t(j)]);
               });
    };
    // 3. the norms of the initial set and of the input
    out.n_r = norms(out.c, out.G);
    out.n_u = norms(out.uc, out.GU);
    // 4. the vectors with their norms
    return out;
}


// The constants of a window -----------------------------------------------------------------------

std::optional<VerifyKrylovSetup> priv_verify_krylov_setup(const KrylovWindow &W, double dt) {
    // 1. the scales of H
    VerifyKrylovSetup out;
    out.s = priv_verify_balance_scales(W.H_host, W.order);
    // 2. all positive, else no enclosure
    if (!aux_positive(out.s)) {
        return std::nullopt;
    }
    // 3. the ball of e^{H dt} and [F]
    const std::optional<VerifyExpBall> ball = priv_verify_exp_ball(W.H, out.s, dt);
    VerifyPowers powers(W.H_host, W.order);
    const std::optional<VerifyCorrection> F = priv_verify_correction_state(powers, out.s, dt);
    // 4. without either, no enclosure
    if (!ball || !F) {
        return std::nullopt;
    }
    // 5. the constants: D, r, ||S^-1 D S||, [F] and g_l >= sum_m |F_lm| s_m
    return aux_constants(*ball, *F, W.order, std::move(out));
}


// The stepper -------------------------------------------------------------------------------------

VerifyKrylovStepper::VerifyKrylovStepper(const VerifyKrylovVectors &vectors,
                                         const std::vector<KrylovWindow> &wins, int64_t ratio,
                                         double dt)
    : v_(vectors), wins_(wins), ratio_(ratio), dt_(dt) {}

bool VerifyKrylovStepper::start_window() {
    // 1. the window and its order
    const KrylovWindow &W = wins_[window_];
    k_ = W.order;
    // 2. the scales of H, the ball of e^{H dt} and [F], and what follows from them
    std::optional<VerifyKrylovSetup> setup = priv_verify_krylov_setup(W, dt_);
    // 3. without an enclosure there is no window
    if (!setup) {
        return false;
    }
    // 4. the constants of the window
    set_ = std::move(*setup);
    // 5. the rows of the vectors [c, G, uc, GU]
    rows_ = aux_window_rows(W, v_, k_);
    // 6. their magnitudes against s and g, and W_v e_1
    aux_magnitudes(rows_, set_.s, set_.g, k_, mag_s_, mag_g_, at_y_);
    // 7. the state at the start of the window
    begin_window(W);
    // 8. the window is ready
    return true;
}

void VerifyKrylovStepper::begin_window(const KrylovWindow &W) {
    // 1. y starts at e_1
    y_.assign(size_t(k_), 0.0);
    y_[0] = 1.0;
    // 2. no error yet, the error of the window as the start
    E_ = 0.0;
    err_ = W.error;
    // 3. the steps of the window in the steps of the pass
    left_ = W.steps * ratio_;
    // 4. the next window follows this one
    ++window_;
}

std::optional<double> VerifyKrylovStepper::next() {
    // 1. the next window starts where the last one ends; none is left or computed: no bound
    if (left_ == 0) {
        if (window_ >= wins_.size() || !start_window()) {
            return std::nullopt;
        }
    }
    // 2. y_{i+1} = D y_i, its error E_{i+1}, and [F] y_i
    const double E2 = aux_propagate(set_, y_, E_, y2_, fy_lo_, fy_hi_);
    // 3. per row its term on the step
    row_terms(E2);
    // 4. the integrand of the input, and the bound over the step
    double integrand = 0;
    // 5. the bound is the integral so far plus one step of the integrand
    const double bound = step_bound(integrand);
    // 6. tuning: the points at the step's end, the error and the input's integral from below
    update_floor();
    // 7. on to the next step
    advance(E2, integrand);
    // 8. the bound; one that is not finite, also through the integral so far, bounds nothing
    return std::isfinite(bound) && std::isfinite(integral_) ? std::optional(bound) : std::nullopt;
}

void VerifyKrylovStepper::row_terms(double E2) {
    // 1. the number of rows, and the number of generators of the initial set
    const size_t nr = rows_.size(), m = v_.G.size();
    // 2. room for the point of every row at y_{i+1} and for its term
    at_y2_.resize(nr);
    terms_.resize(nr);
    // 3. the term of every row; the centers c and uc are signed
    for (size_t r = 0; r < nr; ++r) {
        terms_[r] = aux_term(rows_[r], y2_, fy_lo_, fy_hi_, at_y_[r], mag_s_[r], mag_g_[r], E_, E2,
                             r == 0 || r == m + 1, at_y2_[r]);
    }
}

double VerifyKrylovStepper::step_bound(double &integrand) const {
    // 1. the number of generators of the initial set
    const size_t m = v_.G.size();
    // 2. the terms of a vector and its generators: the center's term plus the sum of the others
    const auto sum_terms = [&](size_t first, size_t count) {
        return terms_[first] +
               lean_sum(int64_t(count), [&](int64_t j) { return terms_[first + 1 + size_t(j)]; });
    };
    // 3. the homogeneous bound: c and G
    const double hom = err_ * v_.n_r + sum_terms(0, m);
    // 4. the integrand: uc and GU
    integrand = err_ * v_.n_u + sum_terms(m + 1, v_.GU.size());
    // 5. the bound: the integral so far, plus one step of the integrand
    return (hom + integral_) + dt_ * lean_maximum(integrand, 0.0);
}

void VerifyKrylovStepper::update_floor() {
    // 1. the number of generators of the initial set
    const size_t m = v_.G.size();
    // 2. the error and the center of the initial set at the step's end
    double points = err_ * v_.n_r + at_y2_[0];
    // 3. the generators at the step's end
    for (size_t r = 1; r <= m; ++r) {
        points += std::abs(at_y2_[r]);
    }
    // 4. the input's term on the step, from below
    const double step_low = at_y2_[m + 1] + err_ * v_.n_u;
    // 5. what no finer step removes of the bound
    floor_ = points + integral_low_ + dt_ * std::max(step_low, 0.0);
    // 6. the input's integral from below grows by the step
    integral_low_ += dt_ * step_low;
}

void VerifyKrylovStepper::advance(double E2, double integrand) {
    // 1. the points of the rows move to y_{i+1}
    std::swap(at_y_, at_y2_);
    // 2. the integral of the input grows by the step
    integral_ = integral_ + dt_ * integrand;
    // 3. y moves to y_{i+1}, with its error
    std::swap(y_, y2_);
    E_ = E2;
    // 4. one step less in the window
    --left_;
}


// The bounds --------------------------------------------------------------------------------------

std::optional<std::vector<double>> priv_verify_krylov_bounds(const VerifyKrylovVectors &vectors,
                                                             bool zero_direction,
                                                             const std::vector<KrylovWindow> &wins,
                                                             int64_t ratio, double dt, int64_t N) {
    // 1. a step size that is not positive has no bounds
    if (!(0.0 < dt)) {
        return std::nullopt;
    }
    // 2. the support function of a zero direction is 0
    if (zero_direction) {
        return std::vector<double>(size_t(N), 0.0);
    }
    // 3. the stepper through the windows
    VerifyKrylovStepper stepper(vectors, wins, ratio, dt);
    // 4. the bound of every step, none if a window is missing
    return aux_steps(stepper, N);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
