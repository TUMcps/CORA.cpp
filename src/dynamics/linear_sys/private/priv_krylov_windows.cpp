// priv_krylov_windows - a Krylov trajectory in restart windows, each with a certified bound
//
// The bound of the error of a Krylov subspace grows with e^{t mu}, mu = max(0, mu_A, mu_T) the
// Gershgorin bounds of the quadratic forms of A and of the Hessenberg matrix T, so the trajectory
// is cut into windows as long as the bound at their end stays within the tolerance (tuning), and
// the error of the iterates that the steps of the window form, too. In
// each window the next start is nu V D e_1 from the ball (D, r) of e^{H L}, plus the start's
// error |nu| r sum ||v_l|| and the width; the error is carried by e^{L mu_A+} (the Gershgorin
// carry); where mu_A times the horizon exceeds 1 (RND02: 551, A stable) also in a certified
// Lyapunov weight, the smaller of the two reported. Bit for bit at nearest
// (test_lean_linear_sys_verify_krylov).
//
// Syntax:
//           KrylovWindows traj(A, v, dt, steps, tol, krylov_step, 15, like);
//           KrylovWindows traj(A, v, dt, steps, tol, krylov_step, 15, like, max_order);
//           bool finished = traj.done();
//           KrylovWindow w = traj.next();
//           bool weighted = traj.weighted();
//           std::optional<LyapunovCertificate> c = traj.certificate();
//
// Inputs:
//           A - the products with the matrix
//           v - the start vector (host)
//           time_step - the length of a step; a window is a whole number of them
//           steps - the number of steps of the horizon
//           tol - the tolerance of the bound of one window
//           krylov_step - how much the order grows per try
//           first_order - the order of the first try
//           like - a tensor (...) with the backend, device and dtype of V and H
//           max_order - the largest order of a window; optional, default kKrylovMaxOrder
//
// Outputs:
//           finished - whether the windows cover the horizon
//           w - the window: its basis (n, k), the Hessenberg matrix (k, k), the scale |s|,
//               the order, the steps it covers and the error bound
//           weighted - whether the error is carried in a Lyapunov weight (also)
//           c - the certificate of the weight that was tried
//
// See also: priv_krylov_subspace, priv_krylov_float
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.
//    [2] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the restart windows, where CORA runs one subspace to the final time.
// CORA.cpp: coracpp/linearSys/krylov_windows
// CORALean: ContDynamics/LinearSys/Krylov/Operations/WindowsFloat.lean
// CORALean: ContDynamics/LinearSys/Krylov/Operations/WindowErrorBoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most steps m <= most whose bound at m dt meets the tolerance (the bound grows with m).
int64_t aux_valid_steps(const KrylovBoundFn &bound, double dt, int64_t most, double tol) {
    if (bound.ok(double(most) * dt, tol, kKrylovSquarings)) {
        return most;
    }
    int64_t low = 0, high = most;
    while (high - low > 1) {
        const int64_t mid = low + (high - low) / 2;
        (bound.ok(double(mid) * dt, tol, kKrylovSquarings) ? low : high) = mid;
    }
    return low;
}


// The order of a window ---------------------------------------------------------------------------

/// A window's order k and the number of steps m it is valid for.
struct Choice {
    int64_t k, m;
};

/// The orders tried in turn, each with its valid steps: the order grows until the window ends the
/// horizon, the cap is reached or it stops growing.
std::vector<Choice> aux_tries(ArnoldiFloat &state, const HostMatVec &A, double dt,
                              int64_t remaining, double tol, int64_t first_order, int step,
                              int64_t max_order) {
    const int64_t cap = std::min(max_order, A.n);
    std::vector<Choice> tried;
    int64_t k = std::min<int64_t>(std::max<int64_t>(first_order, 1), cap);
    for (;; k = std::min<int64_t>(k + step, cap)) {
        priv_arnoldi_extend(state, A, k, machine_eps());
        const KrylovBoundFn bound(state, A.quad_bound(), k);
        const int64_t before = tried.empty() ? 0 : tried.back().m;
        tried.push_back({k, aux_valid_steps(bound, dt, remaining, tol)});
        const int64_t m = tried.back().m;
        if (m >= remaining || k >= cap || (before >= 1 && double(m) < 1.1 * double(before))) {
            break;
        }
    }
    return tried;
}

/// The smallest order within 3 % of the longest window.
Choice aux_pick(const std::vector<Choice> &tried) {
    int64_t best = 0;
    for (const Choice &t : tried) {
        best = std::max(best, t.m);
    }
    for (const Choice &t : tried) {
        if (double(t.m) >= 0.97 * double(best)) {
            return t;
        }
    }
    return tried.back();
}

/// The order and the steps of the next window; refused if not even one step meets the tolerance.
Choice aux_order(ArnoldiFloat &state, const HostMatVec &A, double dt, int64_t remaining, double tol,
                 int64_t first_order, int step, int64_t max_order) {
    const Choice chosen =
        aux_pick(aux_tries(state, A, dt, remaining, tol, first_order, step, max_order));
    if (chosen.m < 1) {
        CORA_FAIL(Error::not_converged,
                  "not even one step of " + std::to_string(dt) +
                      " meets the error bound krylov_error = " + std::to_string(tol) +
                      " with order " + std::to_string(chosen.k) + " (growth rate " +
                      std::to_string(KrylovBoundFn(state, A.quad_bound(), chosen.k).mu()) +
                      "); raise krylov_error or lower time_step");
    }
    return chosen;
}

/// Tuning: a window whose iterates can grow by less than e^x keeps its steps.
constexpr double kIterateGrowth = 10.0;

/// Tuning: the error of the iterates, in eps of the start, that no window is cut below.
constexpr double kIterateError = 1e4;

/// Tuning: the steps after which the error of the iterates y' = D y of the window, which every
/// step carries by ||S^-1 D S|| + r of the ball (D, r) of e^{H dt}, exceeds the tolerance; all
/// steps of the window if it does not. The scaled norm can be above 1 also where e^{tA} decays.
int64_t aux_iterate_steps(const KrylovWindow &window, double dt, double tol) {
    const int64_t k = window.order, m = window.steps;
    const std::vector<double> s = priv_verify_balance_scales(window.H_host, k);
    const double growth = priv_verify_log_norm_up(window.H_host, s, k) * double(m) * dt;
    if (!(growth > kIterateGrowth)) {
        return m;
    }
    const std::optional<VerifyExpBall> ball = priv_verify_exp_ball(window.H, s, dt);
    if (!ball) {
        return m;
    }
    const std::vector<double> D = ball->D.data();
    const double factor = priv_verify_scaled_norm_up(D, s, k) + ball->r;
    const double limit = std::max(tol, kIterateError * machine_eps() * window.norm);
    const double back = window.norm * priv_krylov_norm_up(s);
    // the recursion of the error E of the iterates from e_1, as the steps run it
    std::vector<double> y(size_t(k), 0.0), next(size_t(k), 0.0);
    y[0] = 1.0;
    double E = 0.0;
    for (int64_t i = 0; i < m; ++i) {
        double size = 0.0;
        for (int64_t l = 0; l < k; ++l) {
            size = std::max(size, std::abs(y[size_t(l)]) / s[size_t(l)]);
            next[size_t(l)] = lean_sum(k, [&](int64_t j) { return D[size_t(l * k + j)] * y[j]; });
        }
        E = factor * E + ball->r * size;
        if (back * E > limit) {
            return std::max<int64_t>(i, 1);
        }
        std::swap(y, next);
    }
    return m;
}

/// The window: V (n, k) and H (k, k) of the first k vectors and columns.
KrylovWindow aux_window(const ArnoldiFloat &state, const Tensor &like, int64_t n,
                        const Choice &chosen, double dt, double tol) {
    const int64_t k = chosen.k;
    const auto [V, H] = priv_krylov_basis(state, n, k);
    KrylovWindow window{Tensor::like(like, V, {n, k}),
                        Tensor::like(like, H, {k, k}),
                        state.nu,
                        k,
                        chosen.m,
                        0.0,
                        V,
                        H};
    window.steps = aux_iterate_steps(window, dt, tol);
    return window;
}

/// The length of the window and the errors it adds.
struct Carry {
    double length, local, gershgorin;
};

/// The length m dt and its range checks (they clear `sound` if one fails), the local error and the
/// Gershgorin carry e^{L mu_A+} C + loc.
Carry aux_carry(const ArnoldiFloat &state, const HostMatVec &A, double dt,
                const KrylovWindow &window, double error, bool &sound) {
    const int64_t k = window.order, m = window.steps;
    double length = 0.0, length_down = 0.0;
    for (int64_t i = 0; i < m; ++i) {
        length = dt + length;
    }
    length_down = length;
    const double mu_raw = A.quad_bound();
    const double mu = lean_maximum(0.0, lean_maximum(mu_raw, priv_hessenberg_quad_bound(state, k)));
    const double mu_plus = lean_maximum(mu_raw, 0.0);
    double range = 1.0;
    for (int i = 0; i < 29; ++i) {
        range = range + range;
    }
    const double squarings = double(int64_t(1) << (kKrylovSquarings - 1));
    sound = sound && length <= length_down && 0.0 <= dt && length * mu <= squarings &&
            length * mu_plus <= range;
    const double local = priv_krylov_error_bound(state, mu_raw, k, length, kKrylovSquarings);
    const double growth = std::exp(length * mu_plus);
    return {length, local, growth * error + local};
}

/// The next start of the trajectory and the errors it adds.
struct NextStart {
    std::vector<double> next;
    double added; ///< the start's error and the width of the start
};

/// The next start nu V D e_1 from the ball (D, r) of e^{H L}, and the start's error |nu| r times
/// the norms of V's columns plus the width of the start; `sound` is cleared without a ball.
NextStart aux_next_start(const KrylovWindow &window, const ArnoldiFloat &state, double length,
                         bool &sound) {
    const int64_t n = int64_t(window.V_host.size()) / window.order, k = window.order;
    const std::vector<double> &V = window.V_host;
    const std::optional<VerifyExpBall> ball =
        priv_verify_exp_ball(window.H, std::vector<double>(size_t(k), 1.0), length);
    sound = sound && ball.has_value();
    double start_error = 0.0, gap = 0.0;
    std::vector<double> next(size_t(n), 0.0);
    if (ball) {
        const std::vector<double> D = ball->D.data();
        std::vector<double> width(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const double d =
                lean_sum(k, [&](int64_t l) { return V[size_t(i * k + l)] * D[size_t(l * k)]; });
            next[size_t(i)] = state.nu * d;
            width[size_t(i)] = next[size_t(i)] - next[size_t(i)];
        }
        // |nu| r times the norms of V's columns, and the width of the start
        const double cols = lean_sum(k, [&](int64_t l) {
            std::vector<double> col(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                col[size_t(i)] = V[size_t(i * k + l)];
            }
            return priv_krylov_norm_up(col);
        });
        start_error = (lean_absolute(state.nu) * ball->r) * cols;
        gap = priv_krylov_norm_up(width);
    }
    return {std::move(next), start_error + gap};
}

/// The error of the window: the Gershgorin carry, or with the weight the smaller of it and the
/// weight's bound, which carries on the local error plus the start's.
double aux_carried_error(std::optional<RestartedBound> &weighted, std::vector<KrylovCarry> &carries,
                         const Carry &carry, const NextStart &start) {
    if (!weighted) {
        return carry.gershgorin;
    }
    const double transition = carry.local + start.added;
    const double inside = weighted->window_bound(carry.length, carry.local);
    const double carried = weighted->windows_ok(carry.length)
                               ? RestartedBound::carry_min(carry.gershgorin, inside)
                               : carry.gershgorin;
    carries.push_back({carry.length, carry.local, carry.gershgorin, inside, carried, transition});
    weighted->step(carry.length, transition);
    return carried;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The windows -------------------------------------------------------------------------------------

KrylovWindows::KrylovWindows(HostMatVec A, std::vector<double> v, double time_step, int64_t steps,
                             double tol, int krylov_step, int64_t first_order, const Tensor &like,
                             int64_t max_order)
    : A_(std::move(A)), start_(std::move(v)), dt_(time_step), tol_(tol),
      mu_A_(std::max(0.0, A_.quad_bound())), steps_(steps), first_order_(first_order),
      step_(krylov_step), max_order_(max_order), like_(like) {
    // 1. the weight, if the Gershgorin carry would grow by more than e over the horizon
    if (mu_A_ * time_step * double(steps) > 1.0) {
        // 1.a the certificate of the weight that A holds
        const LyapunovCertificate &c = A_.lyapunov(time_step * double(steps));
        certificate_ = c;
        // 1.b no weight is carried where the check accepts none
        const RestartedBound candidate(c);
        if (candidate.accepted()) {
            weighted_.emplace(candidate);
        }
    }
}


// The restart ------------------------------------------------------------------------------------

KrylovWindow KrylovWindows::next() {
    // 1. Arnoldi starts at v(1) = start / nu with nu = |start|, also where its squares underflow
    ArnoldiFloat state = priv_arnoldi_start(start_);
    // 2. the order and the steps of the window, the order growing until it ends the horizon
    const Choice chosen =
        aux_order(state, A_, dt_, steps_ - done_, tol_, first_order_, step_, max_order_);
    // 3. the window of the first k vectors and columns, cut where its iterates lose the tolerance
    KrylovWindow window = aux_window(state, like_, A_.n, chosen, dt_, tol_);
    // 4. the length m dt with its range checks, the local error and the Gershgorin carry
    const Carry carry = aux_carry(state, A_, dt_, window, error_, sound_);
    // 5. the next start from the ball of e^{H L}, and the start's error
    NextStart start = aux_next_start(window, state, carry.length, sound_);
    // 6. the error of the window: the Gershgorin carry, or the smaller one of the weight
    window.error = aux_carried_error(weighted_, carries_, carry, start);
    // 7. the Gershgorin error at the next start: of the trajectory, not of the min
    error_ = carry.gershgorin + start.added;
    // 8. the window is done, and the trajectory goes on from the next start
    done_ += window.steps;
    start_ = std::move(start.next);
    // 9. the window
    return window;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
