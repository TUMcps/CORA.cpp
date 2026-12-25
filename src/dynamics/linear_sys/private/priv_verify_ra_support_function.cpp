// priv_verify_ra_support_function - reach-avoid verification of a linear system by supports
//
// Only the distance of the set to each halfspace C_s y <= d_s is computed, by supports along the
// directions l_k = (e^{A dt}')^k (C_s C)'. The step shrinks until every halfspace holds for the
// whole horizon or a trajectory of R0 and the center of U hits one.
//
// Only the states that a halfspace sees enter (priv_output_states); the others change no distance.
//
// The errors carry a growth bound of e^{A t}, by an energy weight or the log norm mu. Where the
// error alone hides a distance at an unverified time or a distance overflows, the algorithm runs
// again with a Lyapunov weight (priv_verify_growth); smaller steps would help only at absurd
// counts. This rule is tuning, no part of the proof; a pass that fails by its curvature only
// shrinks its step. Departures from the proof, all to "not verified" with a warning: errors that
// hide a distance with both bounds, a distance not finite, a step below 1e-12, a count of steps
// that is no int, a pass above the memory limit kPassBytes.
//
// Syntax:
//           res = priv_verify_ra_support_function(sys, params, specs, options);
//
// Inputs:
//           sys - linear system
//           params - the options with R0, U and t_final
//           specs - safe and unsafe halfspaces
//           options - the steps of the first pass and the factor of the step size
//
// Outputs:
//           res - whether the specifications are verified (false if undecided at a step below
//                 1e-12, after an overflow or at the memory limit), the iterations, the last step
//                 size and count, the time spent, the falsifying initial state and time
//
// See also: LinearSys::verify
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using reachability
//        analysis with support functions", HSCC 2023.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// CORALean: ContDynamics/LinearSys/Operations/VerifySupportFuncFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifySupportReducedFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/reach_avoid_support_function.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/threads.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_output_states.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_energy.h" // IWYU pragma: keep
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "dynamics/linear_sys/private/priv_verify_growth.h"
#include "dynamics/linear_sys/private/priv_verify_pass_memory.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "global/exact_time.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center (n, 1) and the generators (n, m) of R0 as columns, as the support-function bounds of
/// the initial set are written; each is taken once per verification.
Tensor aux_center_column(const Zonotope &Z) { return Z.center().expand_dims(-1); }
Tensor aux_generator_columns(const Zonotope &Z) { return Z.generators().matrix_transpose(); }


// The tests' record -------------------------------------------------------------------------------

/// The tests' record of the passes (priv_trace_verify_support), none by default.
std::vector<VerifySupportPassRecord> *&aux_record() {
    static std::vector<VerifySupportPassRecord> *record = nullptr;
    return record;
}


// Constants and types -----------------------------------------------------------------------------

constexpr const char *kNotConverged = "the matrices of a step do not converge above the smallest "
                                      "step size";
constexpr const char *kNoBound =
    "no growth bound of the system over the time horizon keeps the rounding errors below the "
    "distance to a halfspace; a shorter time horizon may help";
constexpr const char *kTooLarge =
    "a pass over the steps it needs would take more than 8 GiB of memory; a shorter time horizon "
    "or fewer specifications at once take less";
constexpr const char *kOnBoundary = "no state has an effect on a halfspace, and its distance is 0";
constexpr const char *kOverflow = "a distance to a halfspace overflowed";

/// The windows of the rows, [start, end].
using Windows = std::vector<std::array<double, 2>>;

/// A^i / i!, kept over the passes.
struct Expmat {
    std::optional<VerifyPowers> powers;
    std::vector<double> scales; // balanceScalesFloat of A, for the remainders of F and G
    bool sparse_a = false;      // fewer than a tenth of the entries of A are nonzero
};

/// A^i / i! and the scales of A, and whether A is sparse.
Expmat aux_expmat(const Tensor &A) {
    const std::vector<double> a = A.data();
    const int64_t n = A.shape()[0];
    Expmat E;
    E.powers.emplace(a, n);
    E.scales = priv_verify_balance_scales(a, n);
    const auto nonzeros = std::count_if(a.begin(), a.end(), [](double v) { return v != 0; });
    E.sparse_a = double(nonzeros) < 0.1 * double(n) * double(n);
    return E;
}

/// A matrix by rows, each stored from its first to its last nonzero column.
struct Banded {
    int64_t n = 0;
    std::vector<int64_t> lo, hi, offset; // the columns [lo, hi) of row k start at val[offset[k]]
    std::vector<double> val;
};

/// The halfspaces Cs y <= ds, row-major (nr, p), after every specification is a safe set, each with
/// the times [t0, t1] at which it is required (without a window, all).
struct SpecRows {
    std::vector<double> Cs, ds;
    Windows window;
    int nr = 0;
};


// Linear algebra ----------------------------------------------------------------------------------

/// Whether every value is finite.
bool aux_all_finite(const std::vector<double> &x) {
    return std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); });
}

/// The rows of the (n, n) matrix m by band; the stored share of the entries is the density.
Banded aux_banded(const std::vector<double> &m, int64_t n) {
    Banded b;
    b.n = n;
    b.lo.assign(n, 0);
    b.hi.assign(n, 0);
    b.offset.assign(n + 1, 0);
    for (int64_t k = 0; k < n; ++k) {
        const double *row = &m[k * n];
        int64_t lo = 0, hi = n;
        while (lo < hi && row[lo] == 0) {
            ++lo;
        }
        while (hi > lo && row[hi - 1] == 0) {
            --hi;
        }
        if (lo == hi) {
            lo = hi = 0;
        }
        b.lo[k] = lo;
        b.hi[k] = hi;
        b.val.insert(b.val.end(), row + lo, row + hi);
        b.offset[k + 1] = static_cast<int64_t>(b.val.size());
    }
    return b;
}


// Specifications ----------------------------------------------------------------------------------

/// The halfspaces of the specifications as safe sets C y <= d, with their own normals: an unsafe
/// set a'y <= b is the safe set -a'y <= -b.
SpecRows aux_spec_rows(const std::vector<Specification> &specs) {
    SpecRows rows;
    auto add = [&](const SpecRow &h, double sign, const TimeSpan &window) {
        for (double v : h.a) { // a nonzero row of p entries (checked by verify)
            rows.Cs.push_back(sign * v);
        }
        rows.ds.push_back(sign * h.b);
        rows.window.push_back({window.first, window.second});
        ++rows.nr;
    };
    for (const Specification &spec : specs) {
        const std::vector<SpecRow> halfspaces = priv_spec_rows(spec);
        const TimeSpan window =
            spec.time().value_or(TimeSpan{0.0, std::numeric_limits<double>::infinity()});
        // Each halfspace of a safe set is a row of its own: the set holds if all of them do.
        switch (spec.type()) {
        case SpecType::safe_set:
            for (const SpecRow &h : halfspaces) {
                add(h, 1.0, window);
            }
            break;
        case SpecType::unsafe_set:
            add(halfspaces[0], -1.0, window); // one halfspace (checked by verify)
            break;
        default:
            CORA_FAIL(Error::wrong_value, "unknown specification type");
        }
    }
    return rows;
}

/// The unverified times at the start: per halfspace, its window up to t_final.
std::vector<ExactIntervals> aux_open_times(const SpecRows &rows, double t_final) {
    std::vector<ExactIntervals> open;
    for (const std::array<double, 2> &w : rows.window) {
        open.push_back({{ExactTime(w[0]), ExactTime(std::min(w[1], t_final))}});
    }
    return open;
}

/// Whether a halfspace with the window w is required at the exact time t.
bool aux_required(const std::array<double, 2> &w, const ExactTime &t) {
    return ExactTime(w[0]) <= t && (std::isinf(w[1]) || t <= ExactTime(w[1]));
}

/// Tells why a run ends without a verdict: neither verified nor falsified.
void aux_warn_undecided(const std::string &reason) {
    warn(Warning::unreliable, "the specification is reported as not verified, though it was not "
                              "decided: " +
                                  reason);
}

/// The step size after a pass that does not decide; false if it is below the smallest one.
bool aux_shrink(double &time_step, double factor) {
    time_step *= factor;
    return !(time_step < numerics::kMinTimeStep);
}

/// The count of steps as an int with room for one more (the time points); empty if it has none.
std::optional<int> aux_step_count(double steps) {
    if (!(steps >= 0 && steps < double(std::numeric_limits<int>::max()))) {
        aux_warn_undecided("the time horizon needs more steps than an int counts");
        return std::nullopt;
    }
    return static_cast<int>(steps);
}

/// The initial state c + G sign(l'G) of R0 that reaches the support value of row `row` of ltg.
Tensor aux_extreme_x0(const Zonotope &R0, const std::vector<double> &ltg, std::size_t row) {
    const int64_t m0 = R0.nr_generators();
    std::vector<double> sgn(m0);
    for (int64_t j = 0; j < m0; ++j) {
        const double v = ltg[row * m0 + j];
        sgn[j] = (v > 0) - (v < 0);
    }
    return aux_center_column(R0) +
           aux_generator_columns(R0).matmul(Tensor::like(aux_center_column(R0), sgn, {m0, 1}));
}

/// The hit of row `row` at time t; empty if its distance or the initial state is not finite.
std::optional<Falsification> aux_falsification(const Zonotope &R0, const std::vector<double> &ltg,
                                               std::size_t row, double t, double distance) {
    const Tensor x0 = aux_extreme_x0(R0, ltg, row);
    if (!std::isfinite(distance) || !aux_all_finite(x0.data())) {
        return std::nullopt;
    }
    // c + G sign(l'G) is rounded: the point of a box is moved back into it
    const sets::HostZonotope Z = sets::priv_host_zonotope(R0);
    if (!sets::priv_is_axis_box(Z)) {
        return Falsification{x0, t};
    }
    std::vector<double> point = x0.data();
    sets::priv_into_box(Z, point);
    return Falsification{Tensor::like(x0, point, x0.shape()), t};
}


// Propagation of the directions -------------------------------------------------------------------

/// The rows l_0 = l0, l_{k+1} = l_k D for k < N of one direction, row-major (N + 1, n), each
/// entry summed as the backend's dense product (1, n) x (n, n) sums it: blocks of rows of D,
/// the terms of a block in order from zero, the blocks added in order; zero terms are skipped.
std::vector<double> aux_propagate(const std::vector<double> &l0, const Banded &D, int N) {
    const int64_t n = D.n;
    const int64_t block = n < 128 ? n : (n * 8 < 32000 ? 16 : 4);
    std::vector<double> lt(std::size_t(N + 1) * n, 0.0);
    std::copy(l0.begin(), l0.end(), lt.begin());
    [[maybe_unused]] const int threads = threads_for(n, static_cast<long long>(D.val.size()));
#pragma omp parallel num_threads(threads) if (threads > 1)
    {
#ifdef _OPENMP
        const int64_t t = omp_get_thread_num(), nt = omp_get_num_threads();
#else
        const int64_t t = 0, nt = 1;
#endif
        const int64_t c0 = n * t / nt, c1 = n * (t + 1) / nt;
        std::vector<double> sum(c1 - c0);
        // one step: every thread sums its own columns of the next row from the row before
        for (int step = 0; step < N; ++step) {
            const double *x = &lt[std::size_t(step) * n];
            double *y = &lt[std::size_t(step + 1) * n];
            // the block size of Eigen's gemv: 16 rows of D (4 from n = 4000, all below n = 128)
            for (int64_t k0 = 0; k0 < n; k0 += block) {
                std::fill(sum.begin(), sum.end(), 0.0);
                for (int64_t k = k0; k < std::min(n, k0 + block); ++k) {
                    const double xk = x[k];
                    const int64_t j0 = std::max(c0, D.lo[k]), j1 = std::min(c1, D.hi[k]);
                    if (xk == 0 || j0 >= j1) {
                        continue;
                    }
                    const double *v = &D.val[D.offset[k] - D.lo[k]];
                    for (int64_t j = j0; j < j1; ++j) {
                        sum[j - c0] += xk * v[j];
                    }
                }
                for (int64_t j = c0; j < c1; ++j) {
                    y[j] += sum[j - c0];
                }
            }
            // the next row needs this one whole
#pragma omp barrier
        }
    }
    return lt;
}


// The sound pass ----------------------------------------------------------------------------------

// Sound in the nearest model, as the oracle's `nearest`: no rounding terms, so FTZ is no loss.

constexpr double kBoundLimit = 536870912.0; // 2^29: the largest exponent of the growth bound

/// sum_{j = n-1 .. 0} f(j), each term added in front of the sum of the later ones.
template <class F>
double aux_sum_up(int64_t n, const F &f) {
    double sum = 0;
    for (int64_t j = n - 1; j >= 0; --j) {
        sum = f(j) + sum;
    }
    return sum;
}

// The input's boxes -------------------------------------------------------------------------------

/// The input in state space, B u_c and B G_U (row-major (n, k)), as
/// LinearSys.verifySupportFuncFloat brackets them (points at nearest), and whether either is not
/// zero.
struct SoundInput {
    std::vector<double> u0, M;
    int64_t k = 0;
    bool has_u = false, has_m = false;
};

/// What a run keeps over its passes: the scales, the growth bound kappa e^{t mu}, the initial set's
/// bounds, the rows C_s C and their errors (0 at nearest), the input.
struct SoundRun {
    std::vector<double> s, v, d, E0;
    Windows window; // the times at which each row is required
    double kappa = 1, mu = 0, beta_x = 0;
    Tensor L; // (S, n)
    int S = 0;
    SoundInput in;
    const Zonotope *whole = nullptr; // R0 with every state, for the initial state of a hit
};

/// One step's input at dt (LinearSys.verifyInputSolutionFloat and the box of G u0): the box of w =
/// (int_0^dt e^{sA} ds) u0, the orders P_i M (i < eta, each (n, k)) and their sum, the remainder
/// rho, the box of G u0, and the bounds beta of their scaled row sums.
struct SoundInputBoxes {
    std::vector<double> w_lo, w_hi, Vs, rho, g_lo, g_hi;
    std::vector<std::vector<double>> V;
    double beta_w = 0, beta_g = 0, beta_u = 0;
};


// The support bounds ------------------------------------------------------------------------------

/// The support bounds of X0 = <c, G> along the rows `ltc`, `ltg` (rows of LT times c and G), with
/// the errors E: (lc + sum_j |lg_j|) + E beta and (lc + sum_j |lg_j|) - E beta.
struct SupportBounds {
    std::vector<double> up, down, base;
};
SupportBounds aux_support_bounds(const std::vector<double> &ltc, const std::vector<double> &ltg,
                                 int64_t m0, const std::vector<double> &E, double beta) {
    SupportBounds b{std::vector<double>(ltc.size()), std::vector<double>(ltc.size()),
                    std::vector<double>(ltc.size())};
    for (std::size_t r = 0; r < ltc.size(); ++r) {
        const double g = aux_sum_up(m0, [&](int64_t j) { return std::abs(ltg[r * m0 + j]); });
        const double base = ltc[r] + g;
        b.base[r] = base;
        b.up[r] = base + E[r] * beta;
        b.down[r] = base - E[r] * beta;
    }
    return b;
}

/// The smallest N with N dt >= tf, exactly; empty if an int does not hold it.
std::optional<int> aux_steps_to(const ExactTime &tf, double dt) {
    const std::optional<int> estimate = aux_step_count(std::ceil(tf.nearest() / dt));
    if (!estimate) {
        return std::nullopt;
    }
    int N = *estimate;
    const ExactTime step(dt);
    while (step.times(static_cast<std::uint32_t>(N)) < tf) {
        ++N;
    }
    while (N > 0 && tf <= step.times(static_cast<std::uint32_t>(N - 1))) {
        --N;
    }
    return N;
}

// The input's series ------------------------------------------------------------------------------

/// max(0, max_l x_l / s_l).
double aux_scaled_max(const std::vector<double> &x, const std::vector<double> &s) {
    double beta = 0;
    for (std::size_t l = 0; l < x.size(); ++l) {
        beta = lean_maximum(beta, x[l] / s[l]);
    }
    return beta;
}

/// LinearSys.step_verifySupportInputBoxesFloat at nearest: the input's solution
/// (priv_verify_input_solution) and G u0; empty if a series does not stop by order 74.
std::optional<SoundInputBoxes> aux_input_boxes(Expmat &E, const SoundRun &run, int64_t n,
                                               double dt) {
    const SoundInput &in = run.in;
    const int64_t k = in.k;
    const std::size_t nk = std::size_t(n) * k;
    SoundInputBoxes b;
    b.w_lo.assign(n, 0.0);
    b.w_hi.assign(n, 0.0);
    b.Vs.assign(nk, 0.0);
    b.rho.assign(n, 0.0);
    b.g_lo.assign(n, 0.0);
    b.g_hi.assign(n, 0.0);
    // the input's solution, shared with the zonotope pass
    if (in.has_u || in.has_m) {
        std::optional<VerifyInputSolution> I =
            priv_verify_input_solution(*E.powers, E.scales, dt, in.u0, in.M, k);
        if (!I) {
            return std::nullopt;
        }
        b.w_lo = std::move(I->w_lo);
        b.w_hi = std::move(I->w_hi);
        b.V = std::move(I->V);
        b.Vs = std::move(I->Vs);
        b.rho = std::move(I->rho);
    }
    // G u0, the box of the constant input's curvature term
    if (in.has_u) {
        const std::optional<VerifyCorrection> G =
            priv_verify_correction_input(*E.powers, E.scales, dt);
        if (!G || !aux_all_finite(G->inf) || !aux_all_finite(G->sup)) {
            return std::nullopt;
        }
        for (int64_t l = 0; l < n; ++l) {
            double lo = 0, hi = 0;
            for (int64_t j = n - 1; j >= 0; --j) {
                const double u = in.u0[j];
                if (u == 0) { // G is finite
                    continue;
                }
                const double p = G->inf[std::size_t(l) * n + j] * u;
                const double q = G->sup[std::size_t(l) * n + j] * u;
                lo = lean_minimum(p, q) + lo;
                hi = lean_maximum(p, q) + hi;
            }
            b.g_lo[l] = lo;
            b.g_hi[l] = hi;
        }
    }
    // the bounds of the scaled row sums of w, G u0, and the orders with the remainder
    std::vector<double> mw(n), mg(n), mu(n);
    for (int64_t l = 0; l < n; ++l) {
        mw[l] = lean_maximum(std::abs(b.w_lo[l]), std::abs(b.w_hi[l])) + 0.0;
        mg[l] = lean_maximum(std::abs(b.g_lo[l]), std::abs(b.g_hi[l])) + 0.0;
        double acc = 0;
        for (const std::vector<double> &Vi : b.V) {
            double rs = 0;
            for (int64_t c = k - 1; c >= 0; --c) {
                rs = std::abs(Vi[std::size_t(l) * k + c]) + rs;
            }
            acc = acc + rs;
        }
        mu[l] = acc + b.rho[l];
    }
    b.beta_w = aux_scaled_max(mw, run.s);
    b.beta_g = aux_scaled_max(mg, run.s);
    b.beta_u = aux_scaled_max(mu, run.s);
    return b;
}

/// sum_{l = n-1 .. 0} max(x_l lo_l, x_l hi_l) and the same with min: the dot product of a row with
/// a box, from above and below.
std::array<double, 2> aux_box_dot(const double *x, const std::vector<double> &lo,
                                  const std::vector<double> &hi, int64_t n) {
    double up = 0, dn = 0;
    for (int64_t l = n - 1; l >= 0; --l) {
        const double a = x[l] * lo[l], b = x[l] * hi[l];
        up = lean_maximum(a, b) + up;
        dn = lean_minimum(a, b) + dn;
    }
    return {up, dn};
}


// One sound pass ----------------------------------------------------------------------------------

/// The outcome of a sound pass.
struct SoundPass {
    enum class Kind {
        not_converged,
        no_bound,
        too_large,
        overflow,
        falsified,
        decided
    } kind = Kind::decided;
    std::optional<Falsification> hit;    // the falsifying initial state and time
    std::vector<std::vector<char>> flag; // flag[q][k]: step k verified for halfspace q
    // hidden[q][k]: the error alone keeps the time point k from an answer for halfspace q
    std::vector<std::vector<char>> hidden;
};

/// The name of an outcome of a pass in the record.
std::string aux_outcome(SoundPass::Kind kind) {
    switch (kind) {
    case SoundPass::Kind::not_converged:
        return "notConverged";
    case SoundPass::Kind::no_bound:
        return "noBound";
    case SoundPass::Kind::too_large:
        return "tooLarge";
    case SoundPass::Kind::overflow:
        return "overflow";
    case SoundPass::Kind::falsified:
        return "falsified";
    case SoundPass::Kind::decided:
        break;
    }
    return "decided";
}

/// The values of every step of a pass, at k S + q, as the record takes them.
struct PassValues {
    const SupportBounds &sb;
    const std::vector<double> &err, &curv, &g_up, &cw, &cwd, &cov, &cin, &d;
    int S = 0;
};

/// The lower distance of halfspace q at the time point of the index r = k S + q.
double aux_low(const PassValues &v, std::size_t r, int q) {
    return ((v.sb.down[r] + v.cwd[r]) + v.cin[r]) - v.d[q];
}

/// The step k of halfspace q (r = k S + q): the upper distances a0, a1 at its ends, and `above`,
/// their maximum with the curvature and the input; the step holds if it is below 0.
struct StepBound {
    double a0, a1, above;
};
StepBound aux_step_bound(const PassValues &v, std::size_t r, int q) {
    const std::size_t next = r + v.S;
    const double a0 = (v.sb.up[r] + v.cw[r]) - v.d[q];
    const double a1 = (v.sb.up[next] + v.cw[next]) - v.d[q];
    return {a0, a1, ((lean_maximum(a0, a1) + v.curv[r]) + v.g_up[r]) + v.cov[next]};
}

/// The first `listed` steps of a pass in the record.
void aux_record_steps(VerifySupportPassRecord &out, const PassValues &v, int64_t listed) {
    out.rows = v.S;
    for (int64_t k = 0; k <= listed; ++k) {
        for (int q = 0; q < v.S; ++q) {
            const std::size_t r = std::size_t(k) * v.S + q;
            out.E.push_back(v.err[r]);
            out.up.push_back((v.sb.up[r] + v.cw[r]) - v.d[q]);
        }
    }
    for (int64_t k = 0; k < listed; ++k) {
        for (int q = 0; q < v.S; ++q) {
            const std::size_t r = std::size_t(k) * v.S + q, next = r + v.S;
            out.curv.push_back(v.curv[r]);
            out.input_g.push_back(v.g_up[r]);
            out.cw.push_back(v.cw[next]);
            out.cwd.push_back(v.cwd[next]);
            out.cov.push_back(v.cov[next]);
            out.cin.push_back(v.cin[next]);
            out.low.push_back(aux_low(v, next, q));
            out.flag.push_back(aux_step_bound(v, r, q).above < 0);
        }
    }
}

/// LinearSys.verifySupportPassFloat: N steps of dt; falsification at k dt <= T only. An overflow
/// in the matrices of the step counts as not converged, one in the distances ends the run.
SoundPass aux_sound_pass(const Tensor &A, Expmat &E, const SoundRun &run, const Zonotope &R0,
                         double dt, int N, const ExactTime &T, bool host_rows,
                         VerifySupportPassRecord *record) {
    SoundPass out;
    const int64_t n = A.shape()[0];
    const int S = run.S;
    // the correction matrix F and the exponential with its radius, at dt
    const std::optional<VerifyCorrection> F = priv_verify_correction_state(*E.powers, E.scales, dt);
    if (!F || !aux_all_finite(F->inf) || !aux_all_finite(F->sup)) {
        out.kind = SoundPass::Kind::not_converged;
        return out;
    }
    const std::optional<VerifyExpBall> ball = priv_verify_exp_ball(A, E.scales, dt);
    if (!ball || !std::isfinite(ball->r) || !aux_all_finite(ball->D.data())) {
        out.kind = SoundPass::Kind::not_converged;
        return out;
    }
    // the input's boxes at dt
    const std::optional<SoundInputBoxes> inb = aux_input_boxes(E, run, n, dt);
    if (!inb) {
        out.kind = SoundPass::Kind::not_converged;
        return out;
    }
    // the columns of the products with the rows l_k: along l (wp) and |l| (wa)
    const int64_t m0 = R0.nr_generators();
    const bool has_input = run.in.has_u || run.in.has_m;
    const int64_t k_in = has_input ? run.in.k : 0;
    const int64_t nv = has_input ? static_cast<int64_t>(inb->V.size()) : 0;
    const int64_t wp = 2 * (1 + m0) + (k_in > 0 && nv > 0 ? nv * k_in + k_in : 0);
    const int64_t wa = has_input ? 3 : 2;
    if (priv_verify_pass_bytes(N, S, n, wp + wa) > kPassBytes) {
        out.kind = SoundPass::Kind::too_large;
        return out;
    }
    // F = [Fc +- Fr] and the products the curvature term needs
    const std::size_t nn = std::size_t(n) * n;
    std::vector<double> Fc(nn), Fr(nn), Fm(nn);
    for (std::size_t e = 0; e < nn; ++e) {
        Fc[e] = F->inf[e] + (F->sup[e] - F->inf[e]) * 0.5;
        Fr[e] = lean_maximum(F->sup[e] - Fc[e], Fc[e] - F->inf[e]);
        Fm[e] = std::abs(Fc[e]) + Fr[e];
    }
    // the boxes F_c c, F_c G and F_r v, and beta_f >= |F| v / s
    const Tensor Fct = Tensor::like(A, Fc, {n, n});
    const Tensor wc = Fct.matmul(aux_center_column(R0)), WG = Fct.matmul(aux_generator_columns(R0));
    const Tensor vt = Tensor::like(A, run.v, {n, 1});
    const Tensor wr = Tensor::like(A, Fr, {n, n}).matmul(vt);
    const std::vector<double> fv = Tensor::like(A, Fm, {n, n}).matmul(vt).data();
    double beta_f = 0;
    for (int64_t i = 0; i < n; ++i) {
        beta_f = lean_maximum(beta_f, fv[i] / run.s[i]);
    }
    // the growth bound over one step
    const double a = lean_maximum(run.mu, 0.0) * dt;
    if (!(a <= kBoundLimit)) {
        out.kind = SoundPass::Kind::no_bound;
        return out;
    }
    // the growth f = e^{mu+ dt} of an error over one step, and Y = max(1, kappa)
    const double f = run.mu <= 0.0 ? 1.0 : std::exp(a);
    const double Y = lean_maximum(1.0, run.kappa);
    // the rows l_k (k * S + q), propagated by D
    const Tensor &D = ball->D;
    const int64_t nd = D.shape()[0];
    const bool host = host_rows && D.products_as_eigen();
    const Banded Db = (S == 1 && nd >= 128 && host) ? aux_banded(D.data(), nd) : Banded{};
    Tensor LT;
    if (!Db.val.empty() && (threads_for(nd, static_cast<long long>(Db.val.size())) > 1 ||
                            double(Db.val.size()) < 0.6 * double(nd) * double(nd))) {
        LT = Tensor::like(run.L, aux_propagate(run.L.data(), Db, N), {N + 1, n});
    } else {
        std::vector<Tensor> rows{run.L};
        for (int64_t k = 0; k < N; ++k) {
            rows.push_back(rows.back().matmul(D));
        }
        LT = Tensor::concat(rows, -2);
    }
    // along every row by l: c, G, F_c c, F_c G, P_i M and their sum; by |l|: F_r v, s and rho
    const int64_t mw = WG.shape()[1]; // m0
    std::vector<Tensor> cols{aux_center_column(R0)};
    if (m0 > 0) {
        cols.push_back(aux_generator_columns(R0));
    }
    cols.push_back(wc);
    if (mw > 0) {
        cols.push_back(WG);
    }
    if (k_in > 0 && nv > 0) {
        // the orders side by side, order by order
        std::vector<double> cat(std::size_t(n) * k_in * nv);
        for (int64_t l = 0; l < n; ++l) {
            for (int64_t i = 0; i < nv; ++i) {
                for (int64_t c = 0; c < k_in; ++c) {
                    cat[(std::size_t(l) * nv + i) * k_in + c] =
                        inb->V[std::size_t(i)][std::size_t(l) * k_in + c];
                }
            }
        }
        cols.push_back(Tensor::like(A, cat, {n, nv * k_in}));
        cols.push_back(Tensor::like(A, inb->Vs, {n, k_in}));
    }
    const std::vector<double> lp = LT.matmul(Tensor::concat(cols, -1)).data();
    const Tensor LTabs = LT.abs();
    std::vector<Tensor> acols{wr, Tensor::like(A, run.s, {n, 1})};
    if (has_input) {
        acols.push_back(Tensor::like(A, inb->rho, {n, 1}));
    }
    const std::vector<double> la = LTabs.matmul(Tensor::concat(acols, -1)).data();
    // the columns of the two products, row by row
    const std::size_t rows = std::size_t(N + 1) * S;
    auto columns = [&](const std::vector<double> &P, int64_t width, int64_t from, int64_t count) {
        std::vector<double> out_cols(rows * std::size_t(count));
        for (std::size_t r = 0; r < rows; ++r) {
            for (int64_t j = 0; j < count; ++j) {
                out_cols[r * count + j] = P[r * width + from + j];
            }
        }
        return out_cols;
    };
    const std::vector<double> ltc = columns(lp, wp, 0, 1);
    const std::vector<double> ltg = columns(lp, wp, 1, m0);
    const std::vector<double> lw = columns(lp, wp, 1 + m0, 1);
    const std::vector<double> lg1 = columns(lp, wp, 2 + m0, mw);
    const std::vector<double> lv = columns(lp, wp, 2 + m0 + mw, k_in > 0 ? nv * k_in : 0);
    const std::vector<double> lvs = columns(lp, wp, 2 + m0 + mw + nv * k_in, k_in > 0 ? k_in : 0);
    const std::vector<double> lr = columns(la, wa, 0, 1);
    const std::vector<double> wn = columns(la, wa, 1, 1);
    const std::vector<double> lrho = has_input ? columns(la, wa, 2, 1) : std::vector<double>{};
    // the errors Y acc_k, acc_0 = E0 and acc_{k+1} = f acc_k + ||l_k||_s r
    std::vector<double> err(rows);
    {
        std::vector<double> acc = run.E0;
        for (int64_t k = 0; k <= N; ++k) {
            for (int q = 0; q < S; ++q) {
                const std::size_t r = std::size_t(k) * S + q;
                err[r] = Y * acc[q];
                acc[q] = f * acc[q] + wn[r] * ball->r;
            }
        }
    }
    const SupportBounds sb = aux_support_bounds(ltc, ltg, m0, err, run.beta_x);
    // the input along every row l_k, k < N: l'w, l'(G u0), the outer and inner support, summed
    const std::size_t steps = std::size_t(N) * S;
    std::vector<double> w_up(steps, 0.0), w_down(steps, 0.0), g_up(steps, 0.0), outer(steps, 0.0),
        inner(steps, 0.0), far_step(steps, 0.0), near_step(steps, 0.0);
    if (has_input) { // without an input every term is 0, as in CORALean
        const int64_t k = k_in;
        const std::vector<double> LTd = LT.data();
        [[maybe_unused]] const int threads = threads_for(static_cast<int64_t>(steps), n);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
        for (int64_t ri = 0; ri < static_cast<int64_t>(steps); ++ri) {
            const auto r = static_cast<std::size_t>(ri);
            const double *x = &LTd[r * n];
            const double e = err[r];
            const std::array<double, 2> wd = aux_box_dot(x, inb->w_lo, inb->w_hi, n);
            const std::array<double, 2> gd = aux_box_dot(x, inb->g_lo, inb->g_hi, n);
            w_up[r] = (wd[0] + 0.0) + e * inb->beta_w;
            w_down[r] = (wd[1] + 0.0) - e * inb->beta_w;
            g_up[r] = (gd[0] + 0.0) + e * inb->beta_g;
            // the orders' |l' V_i,c| in their order, the remainder, the error
            double t1 = 0;
            for (int64_t i = 0; i < nv; ++i) {
                double rs = 0;
                for (int64_t c = k - 1; c >= 0; --c) {
                    rs = std::abs(lv[(r * nv + i) * k + c]) + rs;
                }
                t1 = t1 + rs;
            }
            const double t2 = lrho[r];
            outer[r] = (t1 + t2) + e * inb->beta_u;
            double mig = 0;
            for (int64_t c = k - 1; c >= 0; --c) {
                mig = std::abs(lvs[r * k + c]) + mig;
            }
            inner[r] = (mig - t2) - e * inb->beta_u;
            far_step[r] = wd[0] + (t1 + t2);
            near_step[r] = wd[1] + (mig - t2);
        }
    }
    // the sums over the steps before: cw, cwd (l'w), cov (outer), cin (inner), at k = 0 .. N
    const std::size_t rows_all = std::size_t(N + 1) * S;
    std::vector<double> cw(rows_all, 0.0), cwd(rows_all, 0.0), cov(rows_all, 0.0),
        cin(rows_all, 0.0);
    // the input's outer and inner sums without the errors, and the errors in them
    std::vector<double> far_sum(rows_all, 0.0), near_sum(rows_all, 0.0), share(rows_all, 0.0);
    for (int64_t k = 0; k < N; ++k) {
        for (int q = 0; q < S; ++q) {
            const std::size_t r = std::size_t(k) * S + q, next = r + S;
            far_sum[next] = far_sum[r] + far_step[r];
            near_sum[next] = near_sum[r] + near_step[r];
            share[next] = share[r] + (has_input ? err[r] * (inb->beta_w + inb->beta_u) : 0.0);
            cw[next] = cw[r] + w_up[r];
            cwd[next] = cwd[r] + w_down[r];
            cov[next] = cov[r] + outer[r];
            cin[next] = cin[r] + inner[r];
        }
    }
    // the curvature of every step, with the error's share
    std::vector<double> curv(steps);
    for (std::size_t r = 0; r < steps; ++r) {
        const double t2 = aux_sum_up(mw, [&](int64_t j) { return std::abs(lg1[r * mw + j]); });
        curv[r] = ((lw[r] + t2) + lr[r]) + err[r] * beta_f;
    }
    if (record) {
        record->ran = true;
        record->r_d = ball->r;
        record->Y = Y;
        record->f = f;
        record->beta_f = beta_f;
        record->beta_w = inb->beta_w;
        record->beta_g = inb->beta_g;
        record->beta_u = inb->beta_u;
    }
    const PassValues values{sb, err, curv, g_up, cw, cwd, cov, cin, run.d, S};
    // falsification: the first time point k dt <= T, in order, whose lower distance is above 0
    const ExactTime step(dt);
    for (int64_t k = 1; k <= N; ++k) {
        for (int q = 0; q < S; ++q) {
            const std::size_t r = std::size_t(k) * S + q;
            const double low = aux_low(values, r, q);
            if (!(0 < low)) {
                continue;
            }
            const ExactTime t = step.times(static_cast<std::uint32_t>(k));
            if (t <= T && aux_required(run.window[q], t)) {
                out.hit = aux_falsification(*run.whole, ltg, r, t.nearest(), low);
            }
            if (out.hit) {
                if (record) {
                    aux_record_steps(*record, values, k);
                }
                out.kind = SoundPass::Kind::falsified;
                return out;
            }
        }
    }
    // the time points whose distance is smaller than its error, at any curvature
    out.hidden.assign(S, std::vector<char>(std::size_t(N) + 1, 0));
    for (int64_t k = 0; k <= N; ++k) {
        for (int q = 0; q < S; ++q) {
            const std::size_t r = std::size_t(k) * S + q;
            const double e = err[r] * run.beta_x + share[r];
            const double up = (sb.base[r] + far_sum[r]) - run.d[q];
            const double low = (sb.base[r] + near_sum[r]) - run.d[q];
            out.hidden[q][k] = (up < 0 && 0 <= up + e) || (0 < low && low - e <= 0);
        }
    }
    // the steps: the larger end, the curvature and the outer input; -Inf is no verdict
    if (record) {
        aux_record_steps(*record, values, N);
    }
    out.flag.assign(S, std::vector<char>(N, 0));
    for (int64_t k = 0; k < N; ++k) {
        for (int q = 0; q < S; ++q) {
            const std::size_t r = std::size_t(k) * S + q;
            const auto [a0, a1, above] = aux_step_bound(values, r, q);
            if (!(std::isfinite(a0) && std::isfinite(a1) && std::isfinite(above))) {
                out.kind = SoundPass::Kind::overflow;
                return out;
            }
            out.flag[q][k] = above < 0;
        }
    }
    return out;
}


// The passes --------------------------------------------------------------------------------------

/// B u_c and B G_U, each entry summed from the last index down (at nearest),
/// and whether either is not zero; no input without B.
SoundInput aux_sound_input(const LinearSys &sys, const Zonotope &U, int64_t n) {
    SoundInput in;
    in.u0.assign(n, 0.0);
    if (!sys.B()) {
        return in;
    }
    const std::vector<double> B = sys.B()->data(), uc = U.center().data();
    const std::vector<double> GU = U.generators().data(); // one generator per row
    const int64_t q = sys.B()->shape()[1], k = U.nr_generators();
    in.k = k;
    in.M.assign(std::size_t(n) * k, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        const double *Bl = &B[std::size_t(l) * q];
        in.u0[l] = aux_sum_up(q, [&](int64_t j) { return Bl[j] * uc[j]; });
        for (int64_t c = 0; c < k; ++c) {
            in.M[std::size_t(l) * k + c] =
                aux_sum_up(q, [&](int64_t j) { return Bl[j] * GU[std::size_t(c) * q + j]; });
        }
    }
    for (double v : in.u0) {
        in.has_u = in.has_u || v != 0;
    }
    for (double v : in.M) {
        in.has_m = in.has_m || v != 0;
    }
    return in;
}


// The sound run -----------------------------------------------------------------------------------

/// The first check of LinearSys.verifySupportFuncFloat, at nearest: a halfspace that the initial
/// set violates, by a lower distance above 0; it needs no growth bound.
std::optional<Falsification> aux_initial_hit(const SoundRun &run, const Zonotope &R0) {
    const std::vector<double> lc = run.L.matmul(aux_center_column(R0)).data();
    const std::vector<double> lg = run.L.matmul(aux_generator_columns(R0)).data();
    const SupportBounds b0 = aux_support_bounds(lc, lg, R0.nr_generators(), run.E0, run.beta_x);
    for (int q = 0; q < run.S; ++q) {
        const double low = b0.down[q] - run.d[q];
        if (!(0 < low && run.window[q][0] <= 0)) {
            continue;
        }
        if (std::optional<Falsification> hit = aux_falsification(*run.whole, lg, q, 0.0, low)) {
            return hit;
        }
    }
    return std::nullopt;
}


// The growth bound --------------------------------------------------------------------------------

/// The growth bound kappa e^{mu t} of a system up to t_final, of an energy weight or a log norm.
struct GrowthBound {
    /// Whether the bound lets the certified loop answer: always, unless the errors that it scales
    /// hide a distance, or never (it is not finite).
    enum class Reach { always, unless_hidden, never } reach = Reach::never;
    double kappa = 1, mu = 0;
};

/// The bound kappa e^{mu t} with mu t_final above 1: tried until the errors hide a distance or
/// overflow, out of reach if it is not finite itself.
GrowthBound aux_large_bound(double kappa, double mu) {
    using Reach = GrowthBound::Reach;
    const bool finite = std::isfinite(kappa) && std::isfinite(mu);
    return {finite ? Reach::unless_hidden : Reach::never, kappa, mu};
}

/// The energy weight's bound, else the one of the balanced log norm; up to mu t_final = 1 the
/// errors stay of the size of the rounding.
GrowthBound aux_growth_bound(const std::vector<double> &a, const std::vector<double> &s, int64_t n,
                             double t_final) {
    using Reach = GrowthBound::Reach;
    if (const auto kappa = priv_verify_energy_growth(a, s, n, 1.0 / t_final)) {
        return {Reach::always, *kappa, 1.0 / t_final};
    }
    const double mu = priv_verify_log_norm_up(a, s, n);
    if (lean_maximum(mu, 0.0) * t_final <= 1.0) {
        return {Reach::always, 1.0, mu};
    }
    return aux_large_bound(1.0, mu);
}

/// Whether the error hides the distance at a time point that is still unverified.
bool aux_hides_open_time(const SoundPass &pass, const std::vector<ExactIntervals> &unsat,
                         double dt) {
    const ExactTime step(dt);
    for (std::size_t q = 0; q < unsat.size(); ++q) {
        for (std::size_t k = 0; k < pass.hidden[q].size(); ++k) {
            if (!pass.hidden[q][k]) {
                continue;
            }
            const ExactTime t = step.times(static_cast<std::uint32_t>(k));
            if (std::any_of(unsat[q].begin(), unsat[q].end(),
                            [&](const auto &iv) { return iv[0] <= t && t <= iv[1]; })) {
                return true;
            }
        }
    }
    return false;
}

/// The proven run: its result, or that no step size lets it answer (then without a verdict).
struct SoundVerdict {
    VerifyResult res;
    bool out_of_reach = false;
};

/// What a verification runs on: the system, its initial set and the rows, cut to the states that
/// the rows see, and the whole initial set.
struct Problem {
    LinearSys sys;
    Zonotope R0, whole;
    SpecRows rows;
};

/// Whether every entry of the system and the initial set is finite.
bool aux_finite_data(const LinearSys &sys, const Zonotope &R0) {
    const SparseMatrix *S = sys.A_sparse();
    return aux_all_finite(S ? S->values() : sys.A().data()) &&
           (!sys.B() || aux_all_finite(sys.B()->data())) &&
           (!sys.C() || aux_all_finite(sys.C()->data())) && aux_all_finite(R0.center().data()) &&
           aux_all_finite(R0.generators().data());
}

/// The problem on the states that the rows see; as it is where they see all of them, and where an
/// entry is not finite: such a system is not verified, whether a row sees the entry or not.
Problem aux_visible(const LinearSys &sys, const Zonotope &R0, SpecRows rows) {
    const std::vector<int64_t> states = priv_output_states(sys, rows.Cs);
    const auto n = std::size_t(sys.dim());
    if (states.size() == n || !aux_finite_data(sys, R0)) {
        return {sys, R0, R0, std::move(rows)};
    }
    // without C the rows are over the states
    if (!sys.C()) {
        std::vector<double> Cs;
        for (std::size_t q = 0; q < std::size_t(rows.nr); ++q) {
            for (const int64_t i : states) {
                Cs.push_back(rows.Cs[q * n + std::size_t(i)]);
            }
        }
        rows.Cs = std::move(Cs);
    }
    return {priv_select_states(sys, states), priv_select_states(R0, states), R0, std::move(rows)};
}

/// Whether no row sees a state, none that is required up to t_final is violated and the distance of
/// one of them is 0 (or NaN): no step decides it.
bool aux_on_boundary(const Problem &problem, double t_final) {
    if (problem.sys.dim() > 0) {
        return false;
    }
    bool boundary = false;
    for (std::size_t q = 0; q < problem.rows.ds.size(); ++q) {
        const std::array<double, 2> &w = problem.rows.window[q];
        const double d = problem.rows.ds[q];
        if (!(w[0] <= std::min(w[1], t_final)) || 0 < d) {
            continue;
        }
        if (d < 0) {
            return false;
        }
        boundary = true;
    }
    return boundary;
}

/// LinearSys.verifySupportFuncFloat at nearest, with the accepted candidate `weight` or without
/// candidates; it stops where its growth bound is out of reach.
SoundVerdict aux_verify_sound(const Problem &problem, const Zonotope &U, double t_final,
                              const alg::ReachAvoidSupportFunction &options, Expmat &E,
                              std::chrono::steady_clock::time_point start,
                              const std::optional<VerifyGrowth> &weight = std::nullopt) {
    using Reach = GrowthBound::Reach;
    VerifyResult res;
    auto finish = [&](bool out_of_reach = false) {
        res.computation_time = priv_seconds_since(start);
        if (res.verified || res.falsification) {
            res.decided_by = VerifyLoop::certified;
        }
        return SoundVerdict{res, out_of_reach};
    };
    const LinearSys &sys = problem.sys;
    const Zonotope &R0 = problem.R0;
    const SpecRows &rows = problem.rows;
    const Tensor &A = sys.A();
    const int64_t n = A.shape()[0];
    // the run's constants: the scales, the growth bound, |c| + sum_j |g_j|, the rows C_s C
    SoundRun run;
    run.whole = &problem.whole;
    run.S = rows.nr;
    run.s = E.scales;
    const GrowthBound bound = weight ? aux_large_bound(weight->kappa, weight->rate)
                                     : aux_growth_bound(A.data(), run.s, n, t_final);
    run.kappa = bound.kappa;
    run.mu = bound.mu;
    run.d = rows.ds;
    run.window = rows.window;
    // the scales divide, so none may be 0 or Inf
    if (!std::all_of(run.s.begin(), run.s.end(),
                     [](double s) { return 0 < s && std::isfinite(s); })) {
        return finish(true);
    }
    // |c| + sum_j |g_j| and its largest scaled entry
    const std::vector<double> c = R0.center().data(), G = R0.generators().data();
    const int64_t m0 = R0.nr_generators();
    run.v.resize(n);
    for (int64_t i = 0; i < n; ++i) {
        run.v[i] =
            std::abs(c[i]) + aux_sum_up(m0, [&](int64_t j) { return std::abs(G[j * n + i]); });
        run.beta_x = lean_maximum(run.beta_x, run.v[i] / run.s[i]);
    }
    const Tensor Cs = Tensor::like(A, rows.Cs, {run.S, int64_t(rows.Cs.size()) / run.S});
    run.L = sys.C() ? Cs.matmul(*sys.C()) : Cs;
    run.E0.assign(run.S, 0.0); // the bracket of C_s C is a point at nearest
    run.in = aux_sound_input(sys, U, n);
    // the initial set
    res.falsification = aux_initial_hit(run, R0);
    if (res.falsification) {
        return finish();
    }
    if (bound.reach == Reach::never) {
        return finish(true);
    }
    double dt = t_final / options.steps;
    const ExactTime T(t_final);
    ExactTime tf = T;
    std::vector<ExactIntervals> unsat = aux_open_times(rows, t_final);
    while (true) {
        // a pass of dt to tf: falsified, undecided, or its verified steps removed
        const std::optional<int> count = aux_steps_to(tf, dt);
        if (!count) {
            return finish();
        }
        const int N = *count;
        ++res.iterations;
        res.time_step = dt;
        res.num_steps = N;
        // the pass, in the tests' record if there is one
        std::vector<VerifySupportPassRecord> *record = aux_record();
        if (record) {
            record->push_back({});
            record->back().time_step = dt;
            record->back().steps = N;
            record->back().weighted = weight.has_value();
        }
        const SoundPass pass =
            aux_sound_pass(A, E, run, R0, dt, N, T, E.sparse_a, record ? &record->back() : nullptr);
        if (record) {
            record->back().outcome = aux_outcome(pass.kind);
        }
        if (pass.kind == SoundPass::Kind::not_converged) {
            if (!aux_shrink(dt, options.shrink)) {
                aux_warn_undecided(kNotConverged);
                return finish();
            }
            continue;
        }
        // the passes that end the run
        if (pass.kind == SoundPass::Kind::too_large) {
            aux_warn_undecided(kTooLarge);
            return finish();
        }
        if (pass.kind == SoundPass::Kind::overflow) {
            if (bound.reach == Reach::unless_hidden) {
                return finish(true);
            }
            aux_warn_undecided(kOverflow);
            return finish();
        }
        if (pass.kind == SoundPass::Kind::no_bound) {
            return finish(true);
        }
        if (pass.kind == SoundPass::Kind::falsified) {
            res.falsification = pass.hit;
            return finish();
        }
        // the verified steps leave the unverified times
        bool all_verified = true;
        ExactTime last;
        for (int q = 0; q < run.S; ++q) {
            ExactTime t0;
            const ExactTime step(dt);
            for (int64_t k = 0; k < N; ++k) {
                const ExactTime t1 = t0 + step;
                if (pass.flag[q][k]) {
                    priv_verify_setdiff(unsat[q], t0, t1);
                }
                t0 = t1;
            }
            // what is left, and its latest end: the next pass's horizon
            for (const auto &iv : unsat[q]) {
                all_verified = false;
                if (last < iv[1]) {
                    last = iv[1];
                }
            }
        }
        if (all_verified) {
            break;
        }
        // a distance below its error: smaller steps do not help
        if (bound.reach == Reach::unless_hidden && aux_hides_open_time(pass, unsat, dt)) {
            return finish(true);
        }
        tf = last;
        if (!aux_shrink(dt, options.shrink)) {
            return finish();
        }
    }
    res.verified = true;
    return finish();
}


/// `first`, or where its bound is out of reach the run with a Lyapunov weight of
/// priv_verify_growth; if that has none or is out of reach too, a warning says why.
VerifyResult aux_weighted_run(const Problem &problem, const Zonotope &U, double t_final,
                              const alg::ReachAvoidSupportFunction &options, Expmat &E,
                              std::chrono::steady_clock::time_point start, SoundVerdict first) {
    if (!first.out_of_reach) {
        return first.res;
    }
    const Tensor &A = problem.sys.A();
    const std::optional<VerifyGrowth> weight =
        priv_verify_growth(A.data(), E.scales, A.shape()[0], t_final);
    if (weight) {
        first = aux_verify_sound(problem, U, t_final, options, E, start, weight);
    }
    if (first.out_of_reach) {
        aux_warn_undecided(kNoBound);
    }
    return first.res;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_trace_verify_support(std::vector<VerifySupportPassRecord> *record) {
    // 1. the record of the passes to come
    aux_record() = record;
}

VerifyResult priv_verify_ra_support_function(const LinearSys &sys, const Zonotope &R0,
                                             const Zonotope &U, double t_final,
                                             const std::vector<Specification> &specs,
                                             const alg::ReachAvoidSupportFunction &options) {
    // 1. the halfspaces as rows, the states that they see, A^i / i! and the scales
    const auto start = std::chrono::steady_clock::now();
    const Problem problem = aux_visible(sys, R0, aux_spec_rows(specs));
    Expmat E = aux_expmat(problem.sys.A());
    // 2. nothing to search where the distances are constant and one is 0
    if (aux_on_boundary(problem, t_final)) {
        aux_warn_undecided(kOnBoundary);
        VerifyResult undecided;
        undecided.computation_time = priv_seconds_since(start);
        return undecided;
    }
    // 3. the run with the energy weight or the log norm of the system
    const SoundVerdict run = aux_verify_sound(problem, U, t_final, options, E, start);
    // 4. its verdict; where the errors outgrow a distance, that of the run with a Lyapunov weight
    return aux_weighted_run(problem, U, t_final, options, E, start, run);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
