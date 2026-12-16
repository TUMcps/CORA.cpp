// priv_lin_error_bound - the error bookkeeping of the adaptive reachability algorithm
//
// The methods of LinErrorBound: bounds per step, accumulation of the committed errors, the
// consistency check at the end, the allocation of emax to the reduction error, and the prediction
// of the next time step size by approximation functions or bisection.
//
// Syntax:
//           LinErrorBound errs(emax, t_final);
//           errs.next_bounds(time_step, t, k, kIter);
//
// Inputs:
//           emax - error margin
//           t_final - time horizon
//
// Outputs:
//           res - whether the committed errors respect their bounds (check_errors)
//           time_step - the next trial step size (estimate_time_step_size)
//
// See also: priv_reach_adaptive
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/classes/linErrorBound.m
// CORA.cpp: coracpp/global/lin_error_bound
// CORALean: ContDynamics/LinearSys/Operations/LinErrorBoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_lin_error_bound.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// Sets v[k][it], growing the lists as MATLAB does when an element is assigned.
template <class T>
void aux_put(std::vector<std::vector<T>> &v, int k, int it, T val) {
    if (static_cast<int>(v.size()) <= k) {
        v.resize(k + 1);
    }
    if (static_cast<int>(v[k].size()) <= it) {
        v[k].resize(it + 1, T());
    }
    v[k][it] = val;
}

/// The smallest and largest of the values that are not NaN (MATLAB's min and max).
double aux_min(std::initializer_list<double> values) {
    double m = std::numeric_limits<double>::infinity();
    bool any = false;
    for (double v : values) {
        if (!std::isnan(v)) {
            m = any ? std::min(m, v) : v, any = true;
        }
    }
    return any ? m : kNaN;
}

double aux_max(std::initializer_list<double> values) {
    double m = -std::numeric_limits<double>::infinity();
    bool any = false;
    for (double v : values) {
        if (!std::isnan(v)) {
            m = any ? std::max(m, v) : v, any = true;
        }
    }
    return any ? m : kNaN;
}

/// Whether any entry of the list is below (or above) the limit.
bool aux_any_below(const std::vector<double> &v, double limit) {
    for (double x : v) {
        if (x < limit) {
            return true;
        }
    }
    return false;
}

bool aux_any_above(const std::vector<double> &v, double limit) {
    for (double x : v) {
        if (x > limit) {
            return true;
        }
    }
    return false;
}

/// The condition number (2-norm) of the matrix [a b; c d], from its singular values.
double aux_cond2x2(double a, double b, double c, double d) {
    const double frob2 = a * a + b * b + c * c + d * d;
    const double det = std::abs(a * d - b * c);
    const double plus = std::sqrt(std::max(frob2 + 2 * det, 0.0));
    const double minus = std::sqrt(std::max(frob2 - 2 * det, 0.0));
    return (plus + minus) / (plus - minus);
}

/// The solution of [a b; c d] x = r by LU with partial pivoting, as MATLAB's backslash.
void aux_solve2x2(double a, double b, double c, double d, double r1, double r2, double &x1,
                  double &x2) {
    if (std::abs(c) > std::abs(a)) {
        std::swap(a, c);
        std::swap(b, d);
        std::swap(r1, r2);
    }
    const double l = c / a;
    const double u22 = d - l * b;
    const double y2 = r2 - l * r1;
    x2 = y2 / u22;
    x1 = (r1 - b * x2) / a;
}

/// The 2-norm of the column sums |V| of a matrix (n, m): MATLAB's vecnorm(sum(abs(V), 2)).
double aux_row_sum_norm(const Tensor &V) {
    double s = 0;
    for (double v : V.abs_sum().data()) {
        s += v * v;
    }
    return std::sqrt(s);
}

/// Sets v[k] to val, growing the list as MATLAB does when an element is assigned.
void aux_set(std::vector<double> &v, int k, double val) {
    if (static_cast<int>(v.size()) <= k) {
        v.resize(k + 1);
    }
    v[k] = val;
}


// The committed values ----------------------------------------------------------------------------

/// The values of the chosen trial of every step, and which steps have a full error.
struct Committed {
    std::size_t K;
    std::vector<double> t_vec, nonacc, acc, nonacc_bound, acc_bound, red_bound;
    std::vector<char> full;
};

Committed aux_committed(const LinErrorBound &b) {
    Committed c;
    c.K = b.time_steps.size();
    for (std::size_t k = 0; k < c.K; ++k) {
        c.t_vec.push_back(b.time_steps[k][0]);
        c.nonacc.push_back(b.seq_nonacc[k][0]);
        c.acc.push_back(b.step_acc[k][0]);
        c.nonacc_bound.push_back(b.bound_rem[k][0]);
        c.acc_bound.push_back(b.bound_acc[k][0]);
        c.red_bound.push_back(b.bound_red[k][0]);
    }
    c.full.resize(c.K);
    for (std::size_t k = 0; k < c.K; ++k) {
        c.full[k] = !std::isnan(c.nonacc[k]);
    }
    return c;
}

/// The errors of the outer time-point sets, zero for every step if there are none.
std::vector<double> aux_time_point_errors(const std::vector<double> &RoutTpError, std::size_t K) {
    std::vector<double> tp = RoutTpError;
    if (tp.empty()) {
        tp.assign(K, 0.0);
    }
    return tp;
}

/// The bounds and errors the committed values are checked against.
struct Totals {
    std::vector<double> acc_total_bound, total_error, total_error_tp;
};

Totals aux_totals(const LinErrorBound &b, const Committed &c) {
    Totals t{std::vector<double>(c.K), std::vector<double>(c.K), std::vector<double>(c.K)};
    for (std::size_t k = 0; k < c.K; ++k) {
        t.acc_total_bound[k] = b.cum_acc[k] + c.acc_bound[k] - c.acc[k];
        t.total_error[k] = c.nonacc[k] + b.cum_acc[k] - c.acc[k] + b.cum_red[k];
        t.total_error_tp[k] = b.cum_acc[k] + b.cum_red[k];
    }
    return t;
}

/// Clears `res` if an error or a bound is negative, or a full error is above emax.
void aux_check_signs(const LinErrorBound &b, const Committed &c, const Totals &t,
                     const std::vector<double> &RoutError, const std::vector<double> &tp,
                     bool &res) {
    std::vector<double> full_err, full_tp, full_nonacc;
    for (std::size_t k = 0; k < c.K; ++k) {
        if (c.full[k]) {
            full_err.push_back(RoutError[k]);
            full_tp.push_back(tp[k]);
            full_nonacc.push_back(c.nonacc[k]);
        }
    }
    for (const std::vector<double> *v : std::initializer_list<const std::vector<double> *>{
             &full_err, &full_tp, &full_nonacc, &c.acc, &b.step_red, &c.nonacc_bound, &c.acc_bound,
             &c.red_bound, &t.acc_total_bound}) {
        if (aux_any_below(*v, 0.0)) {
            res = false;
        }
    }
    if (aux_any_above(full_err, b.emax) || aux_any_above(full_tp, b.emax)) {
        res = false;
    }
}

/// Clears `internal_ok` if a recomputed full error differs from the ongoing computation.
void aux_check_recomputed(const Committed &c, const Totals &t, const std::vector<double> &RoutError,
                          const std::vector<double> &tp, bool &internal_ok) {
    bool any_tp = false;
    for (double v : tp) {
        any_tp = any_tp || v != 0;
    }
    for (std::size_t k = 0; k < c.K; ++k) {
        if (!c.full[k]) {
            continue;
        }
        const double agree = numerics::kInternalConsistency;
        if (std::abs(t.total_error[k] - RoutError[k]) > agree) {
            internal_ok = false;
        }
        if (any_tp && std::abs(t.total_error_tp[k] - tp[k]) > agree) {
            internal_ok = false;
        }
    }
}

/// Checks the non-accumulating and the accumulating errors and their linearly increasing bound.
void aux_check_accumulating(const LinErrorBound &b, const Committed &c, const Totals &t, bool &res,
                            bool &internal_ok) {
    const std::size_t K = c.K;
    // the non-accumulating errors stay below emax, and below their bounds
    if (aux_any_above(c.nonacc, b.emax)) {
        res = false;
    }
    for (std::size_t k = 0; k < K; ++k) {
        if (c.nonacc[k] > c.nonacc_bound[k]) {
            internal_ok = false;
        }
    }
    // the sums of the accumulating errors stay below emax, each term below its sum and its bound
    if (aux_any_above(b.cum_acc, b.emax) || aux_any_above(b.cum_acc, b.emax - b.bound_red_max)) {
        res = false;
    }
    for (std::size_t k = 0; k < K; ++k) {
        if (c.acc[k] > b.cum_acc[k] || c.acc[k] > c.acc_bound[k]) {
            internal_ok = false;
        }
    }
    // the sums stay below the linearly increasing bound up to the final value
    const double final_value = b.emax - b.bound_red_max;
    double cum_t = 0;
    std::vector<double> cumsum_t(K);
    for (std::size_t k = 0; k < K; ++k) {
        cumsum_t[k] = cum_t += c.t_vec[k];
    }
    for (std::size_t k = 0; k < K; ++k) {
        const double lin_bound = final_value * cumsum_t[k] / cumsum_t[K - 1];
        if (b.cum_acc[k] > lin_bound || lin_bound - t.acc_total_bound[k] < -10 * machine_eps()) {
            internal_ok = false;
        }
    }
}

/// Checks the reduction errors.
void aux_check_reduction(const LinErrorBound &b, const Committed &c, bool &res, bool &internal_ok) {
    if (aux_any_above(b.cum_red, b.emax)) {
        res = false;
    }
    for (std::size_t k = 0; k < c.K; ++k) {
        if (b.step_red[k] > b.cum_red[k] || b.step_red[k] > c.red_bound[k] ||
            b.cum_red[k] > b.bound_red_max) {
            internal_ok = false;
        }
    }
}


// The reduction error -----------------------------------------------------------------------------

constexpr int kErrorSteps = 100; // the sets V_k the error bound of the reduction is taken over
constexpr int kMeshSize = 1000;  // the shares of emax tried for the reduction error

/// The errors of the auxiliary sets V_k = e^{A k dt} dt GU, k = 0, ..., kErrorSteps - 1, from
/// e^{A dt}.
std::vector<double> aux_auxiliary_errors(const Tensor &e_a_dt, const Tensor &GU, double t_final) {
    const double time_step = t_final / kErrorSteps;
    Tensor e_at = e_a_dt.eye_like();
    const Tensor DtU = GU * time_step;
    std::vector<double> err_v(kErrorSteps);
    for (int i = 0; i < kErrorSteps; ++i) {
        const Tensor V = e_at.matmul(DtU);
        e_at = e_at.matmul(e_a_dt);
        err_v[i] = aux_row_sum_norm(V);
    }
    return err_v;
}

/// The cumulative error of the sets ordered by their weight (the share of the total error).
std::vector<double> aux_ordered_cumsum(const std::vector<double> &err_v) {
    double total = 0;
    for (double e : err_v) {
        total += e;
    }
    std::vector<int> tau(kErrorSteps);
    std::iota(tau.begin(), tau.end(), 0);
    std::stable_sort(tau.begin(), tau.end(),
                     [&](int a, int b) { return err_v[a] / total < err_v[b] / total; });
    std::vector<double> cumsum(kErrorSteps);
    double run = 0;
    for (int i = 0; i < kErrorSteps; ++i) {
        cumsum[i] = run += err_v[tau[i]];
    }
    return cumsum;
}

/// The index of the mesh of the share of emax for the reduction error that leaves the smallest
/// final order: how much could be reduced if a share of emax were allocated to the reduction error.
int aux_best_mesh_index(const std::vector<double> &cumsum, double emax) {
    const double d = 1.0 / (kMeshSize - 1);
    double best_final_order = kErrorSteps + 1;
    int min_idx = 1;
    for (int i = 1; i <= kMeshSize - 1; ++i) {
        const double pct = (i - 1) * d;
        int idx = 0;
        for (int j = kErrorSteps; j >= 1; --j) {
            if (cumsum[j - 1] < emax * pct) {
                idx = j;
                break;
            }
        }
        const double N = 1.0 / (1.0 - pct);
        const double final_order = idx == 0 ? N * (kErrorSteps + 1) : N * (kErrorSteps + 1 - idx);
        if (final_order < best_final_order) {
            best_final_order = final_order;
            // the index into the mesh is taken from the count of reducible sets
            min_idx = idx;
        }
    }
    return min_idx;
}


// The approximation functions ---------------------------------------------------------------------

/// The initial guess of the coefficients: b = 0 for the quadratic functions.
void aux_initial_coefficients(LinErrorBound &b, int k, int kIter, double dt, bool fullcomp) {
    if (fullcomp) {
        b.coeff_lin_comb_b = b.idv_lin_comb[k][kIter] / dt;
        b.coeff_pu_tauk_b = b.idv_pu_tauk[k][kIter] / dt;
        b.coeff_f_a = b.idv_f[k][kIter] / (dt * dt);
        b.coeff_f_b = 0;
        b.coeff_g_a = b.idv_g[k][kIter] / (dt * dt);
        b.coeff_g_b = 0;
    }
    b.coeff_pu_tkplus1_a = b.idv_pu_tkplus1[k][kIter] / (dt * dt);
    b.coeff_pu_tkplus1_b = 0;
}

/// The coefficients a dt^2 + b dt through the values of the two most recent trials.
void aux_fit_coefficients(LinErrorBound &b, int k, int kIter, double dt, bool fullcomp) {
    if (fullcomp) {
        b.coeff_lin_comb_b = b.idv_lin_comb[k][kIter] / dt;
        b.coeff_pu_tauk_b = b.idv_pu_tauk[k][kIter] / dt;
    }
    const double dt_prev = b.time_steps[k][kIter - 1];
    const double m11 = dt_prev * dt_prev, m12 = dt_prev, m21 = dt * dt, m22 = dt;
    if (std::abs(1 / aux_cond2x2(m11, m12, m21, m22)) < machine_eps()) {
        CORA_FAIL(Error::special_error, "estimation of the time step size failed");
    }
    aux_solve2x2(m11, m12, m21, m22, b.idv_pu_tkplus1[k][kIter - 1], b.idv_pu_tkplus1[k][kIter],
                 b.coeff_pu_tkplus1_a, b.coeff_pu_tkplus1_b);
    if (fullcomp) {
        aux_solve2x2(m11, m12, m21, m22, b.idv_f[k][kIter - 1], b.idv_f[k][kIter], b.coeff_f_a,
                     b.coeff_f_b);
        if (b.coeff_f_b < 0) {
            // A negative b cannot occur (the error is positive): use the last value only.
            b.coeff_f_b = 0;
            b.coeff_f_a = b.idv_f[k][kIter] / (dt * dt);
        }
        aux_solve2x2(m11, m12, m21, m22, b.idv_g[k][kIter - 1], b.idv_g[k][kIter], b.coeff_g_a,
                     b.coeff_g_b);
    }
}


// The bisection -----------------------------------------------------------------------------------

/// The first trial: the lower bracket is 0, the upper is the first step size.
void aux_first_bracket(LinErrorBound &b, int k, int kIter, double time_step, bool acc_ok,
                       double acc_perc, bool nonacc_ok, double nonacc_perc) {
    b.bisect_lb_time_step_acc = b.bisect_lb_acc = b.bisect_lb_acc_perc = 0;
    b.bisect_lb_accok = true;
    b.bisect_lb_time_step_nonacc = b.bisect_lb_nonacc = b.bisect_lb_nonacc_perc = 0;
    b.bisect_lb_nonaccok = true;
    b.bisect_ub_time_step_acc = time_step;
    b.bisect_ub_acc = b.idv_pu_tkplus1[k][kIter];
    b.bisect_ub_accok = acc_ok;
    b.bisect_ub_acc_perc = acc_perc;
    b.bisect_ub_time_step_nonacc = time_step;
    b.bisect_ub_nonacc = b.seq_nonacc[k][kIter];
    b.bisect_ub_nonaccok = nonacc_ok;
    b.bisect_ub_nonacc_perc = nonacc_perc;
}

/// The bracket of the accumulating error: a step size that fails the check, or exceeds the bracket,
/// is the new upper bound, any other the new lower bound.
void aux_update_acc_bracket(LinErrorBound &b, int k, int kIter, double time_step, bool acc_ok,
                            double acc_perc) {
    if (!acc_ok || time_step > b.bisect_ub_time_step_acc) {
        if (time_step > b.bisect_ub_time_step_acc) {
            b.bisect_lb_time_step_acc = b.bisect_ub_time_step_acc;
            b.bisect_lb_acc = b.bisect_ub_acc;
            b.bisect_lb_accok = b.bisect_ub_accok;
            b.bisect_lb_acc_perc = b.bisect_ub_acc_perc;
        }
        b.bisect_ub_time_step_acc = time_step;
        b.bisect_ub_acc = b.idv_pu_tkplus1[k][kIter];
        b.bisect_ub_accok = acc_ok;
        b.bisect_ub_acc_perc = acc_perc;
    } else {
        b.bisect_lb_time_step_acc = time_step;
        b.bisect_lb_acc = b.idv_pu_tkplus1[k][kIter];
        b.bisect_lb_accok = acc_ok;
        b.bisect_lb_acc_perc = acc_perc;
    }
}

/// The bracket of the non-accumulating error, as the one of the accumulating error.
void aux_update_nonacc_bracket(LinErrorBound &b, int k, int kIter, double time_step, bool nonacc_ok,
                               double nonacc_perc) {
    if (!nonacc_ok || time_step > b.bisect_ub_time_step_nonacc) {
        if (time_step > b.bisect_ub_time_step_nonacc) {
            b.bisect_lb_time_step_nonacc = b.bisect_ub_time_step_nonacc;
            b.bisect_lb_nonacc = b.bisect_ub_nonacc;
            b.bisect_lb_nonaccok = b.bisect_ub_nonaccok;
            b.bisect_lb_nonacc_perc = b.bisect_ub_nonacc_perc;
        }
        b.bisect_ub_time_step_nonacc = time_step;
        b.bisect_ub_nonacc = b.seq_nonacc[k][kIter];
        b.bisect_ub_nonaccok = nonacc_ok;
        b.bisect_ub_nonacc_perc = nonacc_perc;
    } else {
        b.bisect_lb_time_step_nonacc = time_step;
        b.bisect_lb_nonacc = b.seq_nonacc[k][kIter];
        b.bisect_lb_nonaccok = nonacc_ok;
        b.bisect_lb_nonacc_perc = nonacc_perc;
    }
}


// The step size prediction ------------------------------------------------------------------------

/// The step size at which all errors meet the remaining error of the step: a quadratic equation.
double aux_remaining_error_step(const LinErrorBound &b, int k, int kIter, double safety_factor) {
    const double a = b.coeff_pu_tkplus1_a + b.coeff_f_a + b.coeff_g_a;
    const double bb =
        b.coeff_pu_tkplus1_b + b.coeff_f_b + b.coeff_g_b + b.coeff_lin_comb_b + b.coeff_pu_tauk_b;
    const double c = -b.bound_rem[k][kIter];
    const double root = std::sqrt(bb * bb - 4 * a * c);
    return safety_factor * aux_max({1 / (2 * a) * (-bb + root), 1 / (2 * a) * (-bb - root)});
}

/// The step size at which the accumulating error meets the linearly increasing bound (extrapolated
/// from the bracket), or at which the bisection ends; the slope of the error is returned too.
double aux_accumulating_step(const LinErrorBound &b, double t, int k, double eacc_total,
                             double &slope_acc) {
    const double inf = std::numeric_limits<double>::infinity();
    if (b.bisect_ub_accok) {
        // Extrapolate the linear trend of the error up to the linear bound.
        const double bound_slope = (b.emax - b.bound_red_max) / b.t_final;
        slope_acc = (b.bisect_ub_acc - b.bisect_lb_acc) /
                    (b.bisect_ub_time_step_acc - b.bisect_lb_time_step_acc);
        if (slope_acc < bound_slope) {
            return inf;
        }
        const double add =
            (bound_slope * (t + b.bisect_lb_time_step_acc) - eacc_total - b.bisect_lb_acc) /
            (slope_acc - bound_slope);
        return b.bisect_lb_time_step_acc + add;
    }
    // Bisection: the first step halves; later ones assume a quadratic decrease.
    const double factor = k == 0 ? 0.5
                                 : std::sqrt((0.95 - b.bisect_lb_acc_perc) /
                                             (b.bisect_ub_acc_perc - b.bisect_lb_acc_perc));
    return b.bisect_lb_time_step_acc +
           factor * (b.bisect_ub_time_step_acc - b.bisect_lb_time_step_acc);
}

/// The step size for the non-accumulating error (all errors if the input is a set), for safety
/// infinite if the slopes misbehave.
double aux_nonaccumulating_step(const LinErrorBound &b, double t, int k, bool is_u,
                                double eacc_total, double slope_acc) {
    const double inf = std::numeric_limits<double>::infinity();
    // the trend of the error up to the remaining margin, or the bisection step
    double pred_enonacc;
    if (b.bisect_ub_nonaccok) {
        const double slope_nonacc = (b.bisect_ub_nonacc - b.bisect_lb_nonacc) /
                                    (b.bisect_ub_time_step_nonacc - b.bisect_lb_time_step_nonacc);
        double add;
        if (is_u) {
            add = (b.emax - b.bound_red_max * t / b.t_final - eacc_total - b.bisect_lb_acc -
                   b.bisect_lb_nonacc) /
                  (slope_acc + slope_nonacc - b.bound_red_max / b.t_final);
        } else {
            add = (b.emax - b.bisect_lb_nonacc) / slope_nonacc;
        }
        pred_enonacc = b.bisect_lb_time_step_nonacc + add;
    } else {
        const double factor = k == 0 ? 0.5
                                     : (0.95 - b.bisect_lb_nonacc_perc) /
                                           (b.bisect_ub_nonacc_perc - b.bisect_lb_nonacc_perc);
        pred_enonacc = b.bisect_lb_time_step_nonacc +
                       factor * (b.bisect_ub_time_step_nonacc - b.bisect_lb_time_step_nonacc);
    }
    return pred_enonacc < 0 ? inf : pred_enonacc;
}

/// Whether the proposal of the approximation functions is refused: below a lower bracket, above a
/// failed upper one or below a held one.
bool aux_proposal_refused(const LinErrorBound &b, double time_step) {
    const double lbs[2] = {b.bisect_lb_time_step_acc, b.bisect_lb_time_step_nonacc};
    const double ubs[2] = {b.bisect_ub_time_step_acc, b.bisect_ub_time_step_nonacc};
    const bool oks[2] = {b.bisect_ub_accok, b.bisect_ub_nonaccok};
    bool refuse = false;
    for (int i = 0; i < 2; ++i) {
        refuse = refuse || time_step <= lbs[i] || (time_step >= ubs[i] && !oks[i]) ||
                 (time_step <= ubs[i] && oks[i]);
    }
    return refuse;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Bounds and bookkeeping --------------------------------------------------------------------------

LinErrorBound::LinErrorBound(double emax_, double t_final_) : emax(emax_), t_final(t_final_) {
    // 1. the error margin is a positive number
    if (!std::isfinite(emax_) || emax_ <= 0) {
        CORA_FAIL(Error::wrong_value, "the error margin must be a positive number");
    }
    // 2. the time horizon is not negative
    if (!std::isfinite(t_final_) || t_final_ < 0) {
        CORA_FAIL(Error::wrong_value, "the time horizon must be non-negative");
    }
}

void LinErrorBound::next_bounds(double time_step, double t, int k, int kIter) {
    // 1. the trial step size
    aux_put(time_steps, k, kIter, time_step);
    // 2. the margin of the step: emax without the final reduction error and the error accumulated
    aux_set(bound_remacc, k, k == 0 ? emax - bound_red_max : emax - bound_red_max - cum_acc[k - 1]);
    // 3. the accumulating error may use the share of the margin that the step has of the time left
    aux_put(bound_acc, k, kIter, bound_remacc[k] * time_step / (t_final - t));
    // 4. the reduction error grows linearly up to its bound
    const double bound_red_tk = bound_red_max * (t + time_step) / t_final;
    // 5. the bounds of the step: the first step has the whole margin, later ones what is left
    if (k == 0) {
        aux_put(bound_red, k, kIter, bound_red_tk);
        aux_put(bound_rem, k, kIter, emax - bound_red_tk);
    } else {
        aux_put(bound_red, k, kIter, bound_red_tk - cum_red[k - 1]);
        aux_put(bound_rem, k, kIter, emax - bound_red_tk - cum_acc[k - 1]);
    }
}

void LinErrorBound::accumulate_errors(int k, int kIter) {
    // 1. the first step starts the running sums, later ones add to them
    if (k == 0) {
        cum_acc = {step_acc[k][kIter]};
        cum_red = {step_red[k]};
    } else {
        cum_acc.push_back(cum_acc.back() + step_acc[k][kIter]);
        cum_red.push_back(cum_red.back() + step_red[k]);
    }
}

void LinErrorBound::remove_redundant_values(int k, int kIter) {
    // 1. a step is kept by its chosen iteration only
    for (PerStep *v : {&seq_nonacc, &idv_pu_tkplus1, &idv_f, &idv_g, &idv_lin_comb, &idv_pu_tauk,
                       &step_acc, &bound_rem, &bound_acc, &bound_red}) {
        (*v)[k] = {(*v)[k][kIter]};
    }
    // 2. the step size is the last per-step list
    time_steps[k] = {time_steps[k][kIter]};
}

void LinErrorBound::full_errors(int k, double &RcontError, double &RcontTpError) const {
    // 1. the non-accumulating error contains the accumulating error of the last step
    RcontError =
        k == 0 ? seq_nonacc[k][0] + cum_red[k] : seq_nonacc[k][0] + cum_acc[k - 1] + cum_red[k];
    // 2. the time-point error has no non-accumulating part
    RcontTpError = cum_acc[k] + cum_red[k];
}


// Checks ------------------------------------------------------------------------------------------

bool LinErrorBound::check_errors(const std::vector<double> &RoutError,
                                 const std::vector<double> &RoutTpError, bool &internal_ok) const {
    // 1. the errors respect their bounds, and the bookkeeping is consistent, until a check fails
    bool res = true;
    internal_ok = true;
    // 2. the values of the chosen trial of every step
    const Committed c = aux_committed(*this);
    // 3. the errors of the time-point sets
    const std::vector<double> tp = aux_time_point_errors(RoutTpError, c.K);
    // 4. the bounds and errors the committed values are checked against
    const Totals totals = aux_totals(*this, c);
    // 5. all errors and bounds are non-negative; the full errors stay below emax
    aux_check_signs(*this, c, totals, RoutError, tp, res);
    // 6. the recomputed full errors match the ongoing computation
    aux_check_recomputed(c, totals, RoutError, tp, internal_ok);
    // 7. non-accumulating errors, accumulating errors and their linearly increasing bound
    aux_check_accumulating(*this, c, totals, res, internal_ok);
    // 8. reduction errors
    aux_check_reduction(*this, c, res, internal_ok);
    // 9. whether the errors respect their bounds
    return res;
}


// Reduction error ---------------------------------------------------------------------------------

void LinErrorBound::compute_error_bound_reduction(const Tensor &A, const Tensor &GU) {
    // 1. no input generators: nothing to reduce
    if (GU.abs().sum().item() == 0) {
        bound_red_max = 0;
        return;
    }
    // 2. the share from e^{A dt}, dt = t_final / kErrorSteps
    compute_error_bound_reduction_exp((A * (t_final / kErrorSteps)).expm(), GU);
}

void LinErrorBound::compute_error_bound_reduction_exp(const Tensor &e_a_dt, const Tensor &GU) {
    // 1. no input generators: nothing to reduce
    if (GU.abs().sum().item() == 0) {
        bound_red_max = 0;
        return;
    }
    // 2. the errors of the auxiliary sets V_k = e^{A k dt} dt GU
    const std::vector<double> err_v = aux_auxiliary_errors(e_a_dt, GU, t_final);
    // 3. weights, ordering and the cumulative error of the ordered sets
    const std::vector<double> cumsum = aux_ordered_cumsum(err_v);
    // 4. how much could be reduced if a share of emax were allocated to the reduction error?
    const int min_idx = aux_best_mesh_index(cumsum, emax);
    // 5. the share of emax of the best index of the mesh
    bound_red_max = emax * ((min_idx - 1) * (1.0 / (kMeshSize - 1)));
}


// Approximation functions -------------------------------------------------------------------------

void LinErrorBound::update_coefficients_approx_fun(int k, int kIter, bool fullcomp) {
    // 1. nothing to update without the approximation functions
    if (!use_approx_fun) {
        return;
    }
    // 2. the step size of the trial
    const double dt = time_steps[k][kIter];
    // 3. the first trial: the initial guess
    if (kIter == 0) {
        aux_initial_coefficients(*this, k, kIter, dt, fullcomp);
        return;
    }
    // 4. later trials: a dt^2 + b dt through the two most recent values
    aux_fit_coefficients(*this, k, kIter, dt, fullcomp);
}


// Bisection ---------------------------------------------------------------------------------------

void LinErrorBound::update_bisection(int k, int kIter, bool is_u, double time_step) {
    // 1. whether the errors meet their bounds, and the shares of the bounds they take
    const bool acc_ok = bound_acc_ok[k][kIter], nonacc_ok = bound_nonacc_ok[k][kIter];
    const double acc_perc = step_acc[k][kIter] / bound_acc[k][kIter];
    const double nonacc_perc = seq_nonacc[k][kIter] / bound_rem[k][kIter];
    // 2. the first trial: the lower bound is 0, the upper bound is the first step size
    if (kIter == 0) {
        aux_first_bracket(*this, k, kIter, time_step, acc_ok, acc_perc, nonacc_ok, nonacc_perc);
        return;
    }
    // 3. the bracket of the accumulating error, if the input is a set
    if (is_u) {
        aux_update_acc_bracket(*this, k, kIter, time_step, acc_ok, acc_perc);
    }
    // 4. the same for the non-accumulating error
    aux_update_nonacc_bracket(*this, k, kIter, time_step, nonacc_ok, nonacc_perc);
}


// Step size prediction ----------------------------------------------------------------------------

double LinErrorBound::approx_fun(double t, int k, int kIter, bool fullcomp, double time_step,
                                 double max_time_step) const {
    // 1. the first guess of the first step may be far too large: shrink it before predicting
    if (k == 0 && (seq_nonacc[k][kIter] / bound_rem[k][kIter] > 1e3 ||
                   step_acc[k][kIter] / bound_acc[k][kIter] > 1e3)) {
        return 0.01 * time_step;
    }
    // 2. the safety factor makes the bounds more likely to hold if the functions underestimate
    const double safety_factor = 0.90;
    // 3. the accumulating error meets the linearly increasing bound up to the time horizon
    const double pred_lin_bound =
        safety_factor *
        (1 / coeff_pu_tkplus1_a * (bound_remacc[k] / (t_final - t) - coeff_pu_tkplus1_b));
    // 4. all errors meet the remaining error of the step: a quadratic equation
    const double pred_erem = fullcomp ? aux_remaining_error_step(*this, k, kIter, safety_factor)
                                      : std::numeric_limits<double>::infinity();
    // 5. the smallest of the proposals
    return aux_min({max_time_step, pred_lin_bound, pred_erem});
}

double LinErrorBound::bisection(double t, int k, bool fullcomp, double time_step,
                                double max_time_step, bool is_u) const {
    // 1. the step size is read from the brackets
    (void)time_step;
    // 2. the accumulating error of the steps before
    const double eacc_total = k == 0 ? 0.0 : cum_acc[k - 1];
    // 3. the accumulating error: extrapolation up to the linear bound, or bisection
    double slope_acc = 0;
    const double pred_eacc = is_u ? aux_accumulating_step(*this, t, k, eacc_total, slope_acc)
                                  : std::numeric_limits<double>::infinity();
    // 4. the non-accumulating error
    const double pred_enonacc =
        fullcomp ? aux_nonaccumulating_step(*this, t, k, is_u, eacc_total, slope_acc)
                 : std::numeric_limits<double>::infinity();
    // 5. the smallest of the proposals
    return aux_min({pred_enonacc, pred_eacc, max_time_step});
}

double LinErrorBound::estimate_time_step_size(double t, int k, int kIter, bool fullcomp,
                                              double time_step, double max_time_step, bool is_u) {
    // 1. the approximation functions propose; they are dropped if the proposal is refused
    if (use_approx_fun) {
        time_step = approx_fun(t, k, kIter, fullcomp, time_step, max_time_step);
        use_approx_fun = !aux_proposal_refused(*this, time_step);
    }
    // 2. the approximation functions may have been dropped above: bisection proposes
    if (!use_approx_fun) {
        time_step = bisection(t, k, fullcomp, time_step, max_time_step, is_u);
    }
    // 3. the next trial step size
    return time_step;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
