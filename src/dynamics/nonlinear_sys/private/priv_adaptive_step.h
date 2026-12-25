// priv_adaptive_step - the step of lin-adaptive and poly-adaptive, one template
//
// One step of CORA's linReach_adaptive: passes at step sizes in CORA's outer loop. The first run
// is at the finite horizon (the step size of the step before, scaled by the gain), saving its pass;
// its errors tune the step size (aux_optimaldeltat), at which the second run takes the sets. Where
// the step size equals the horizon the horizon's pass is taken. The first step decreases its step
// size by the decrease factor until the gain is known, and the last one ends at t_final. After a
// step the zero-width dimensions, the orders of the error and the gain (aux_varphiest) are
// updated. A pass that fails halves the step size. CORALean's linReachAdaptiveFloat and
// linReachPolyAdaptiveFloat, whose locals the structure StepLoop holds. The algorithms differ in
// the state, the pass and the Tune (the constants, the pass, the orders, and what happens after a
// step), which the template takes.
//
// Syntax:
//           State next = priv_adaptive_step<State, Pass>(tune, state);
//
// Inputs:
//           tune - the constants of the algorithm and its pass, orders and tensor order
//           state - the state before the step
//
// Outputs:
//           next - the state after the step, its sets unreduced
//
// See also: priv_lin_reach_adaptive.cpp, priv_lin_reach_poly_adaptive.cpp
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
// Written:       12-November-2026
// Last update:   16-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/linReach_adaptive.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "global/exact_time.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {
// The locals --------------------------------------------------------------------------------------

/// The locals of the outer loop of a step (CORALean's LinReachAdaptiveLoop).
template <class State, class Pass>
struct StepLoop {
    State st;
    double time_step, finitehorizon;
    Vec err_adm;
    int run;
    bool last_step, veryfirststep, equal_horizon;
    double zeta_p, zeta_p_h;
    std::optional<std::pair<double, Pass>> horizon; ///< the pass saved at the horizon
};

/// The mask of the dimensions of the minimal order.
inline std::vector<char> priv_order_mask(const std::vector<int> &orders, int minorder) {
    std::vector<char> mask(orders.size());
    for (std::size_t i = 0; i < mask.size(); ++i) {
        mask[i] = orders[i] == minorder;
    }
    return mask;
}


// The runs ----------------------------------------------------------------------------------------

/// The first run, at the finite horizon, after a pass: the locals the loop continues with (run 0
/// where CORA's continue skips the counter).
template <class State, class Pass, class Tune>
StepLoop<State, Pass> priv_horizon_run(const Tune &c, const StepLoop<State, Pass> &L,
                                       const Pass &P) {
    const double decr = c.decr_factor;
    StepLoop<State, Pass> out = L;
    const double zeta_p = L.run != 1 ? L.zeta_p : priv_zeta_p(P.A, L.time_step);
    const State st = c.update_orders(L.st, L.veryfirststep, P);
    const std::vector<char> mask = priv_order_mask(st.orders, st.minorder);
    const double zetaphi = c.zeta_phi[std::size_t(std::min(st.minorder, 2))];
    const Pass &hor = L.horizon ? L.horizon->second : P;
    const double r_radius = c.radius(st);
    Vec decr_err = P.true_error;
    for (double &e : decr_err) {
        e = decr * e;
    }
    if (st.i == 1) {
        if (L.veryfirststep) {
            // save the pass, decrease the step size, and again
            out.st = st;
            out.veryfirststep = false;
            out.zeta_p = out.zeta_p_h = zeta_p;
            out.horizon = std::make_pair(L.time_step, P);
            out.time_step = decr * L.time_step;
            out.err_adm = decr_err;
            out.run = 0;
            return out;
        }
        // the gain from the two passes: below zeta_phi the horizon decreases again
        const double varphi = priv_max_ratio(mask, P.abstrerr, hor.abstrerr);
        if (!(zetaphi <= varphi)) {
            out.st = st;
            out.zeta_p = out.zeta_p_h = zeta_p;
            out.horizon = std::make_pair(L.time_step, P);
            out.finitehorizon = L.time_step;
            out.time_step = decr * L.time_step;
            out.err_adm = decr_err;
            out.run = 0;
            return out;
        }
        // the gain is large enough: tune the step size of the second run
        out.st = st;
        out.st.varphi = varphi;
        out.st.finitehorizon = L.finitehorizon;
        out.st.err_adm_horizon = P.true_error;
        out.zeta_p = zeta_p;
        out.time_step = priv_optimal_delta_t(decr, c.zeta_z, r_radius, priv_norm_up(hor.abstrerr),
                                             L.finitehorizon, varphi, L.zeta_p_h, c.d_h_used);
        out.err_adm = Vec(L.err_adm.size(), 0.0);
        return out;
    }
    // a later step: the step size from the error of this pass, not above the time left
    const double dt = priv_optimal_delta_t(decr, c.zeta_z, r_radius, priv_norm_up(P.abstrerr),
                                           L.finitehorizon, st.varphi, zeta_p, c.d_h_used);
    out.st = st;
    out.st.err_adm_horizon = P.true_error;
    out.zeta_p = zeta_p;
    out.horizon = std::make_pair(L.time_step, P);
    out.err_adm = st.err_adm_deltatopt;
    const ExactTime left = ExactTime(c.t_final) - st.t;
    out.time_step = ExactTime(dt) <= left ? dt : left.rat_up();
    return out;
}

/// The second run (at the tuned step size), or the last step's only one: the locals the loop ends
/// on, with the gain and the errors of the next step.
template <class State, class Pass, class Tune>
StepLoop<State, Pass> priv_finish_run(const Tune &c, const StepLoop<State, Pass> &L,
                                      const Pass &P) {
    // the gain of this step: the ratio, or the estimate for the step size that was tuned
    State st = c.update_orders(L.st, L.veryfirststep, P);
    const std::vector<char> mask = priv_order_mask(st.orders, st.minorder);
    // the horizon's pass, or this one where there is none
    const Pass &hor = L.horizon ? L.horizon->second : P;
    double varphi = st.varphi;
    if (L.equal_horizon) {
        varphi = priv_max_ratio(mask, P.abstrerr, hor.abstrerr);
    } else if (!L.last_step) {
        varphi = priv_varphi_est(L.finitehorizon, L.time_step, hor.abstrerr, P.abstrerr,
                                 c.decr_factor, c.est_mask(mask), st.minorder, c.fuel);
    }
    // the gain, the horizon and the error of this step go to the next one
    st.varphi = varphi;
    st.finitehorizon = L.finitehorizon;
    st.err_adm_deltatopt = P.true_error;
    st = c.after_run(st, P, L.time_step, L.last_step);
    StepLoop<State, Pass> out = L;
    out.st = st;
    out.zeta_p = L.run != 1 ? L.zeta_p : priv_zeta_p(P.A, L.time_step);
    return out;
}


// The failures ------------------------------------------------------------------------------------

/// The pass, or none where a box of it leaves the domain of the dynamics or they overflow over it:
/// then `domain` says why (CORALean repeats such a pass at half the step size, as one that does not
/// converge).
template <class Pass, class Run>
std::optional<Pass> priv_run_in_domain(const Run &run, std::string &domain) {
    try {
        return run();
    } catch (const Error &e) {
        if (e.id() != Error::out_of_domain && e.id() != Error::reach_set_explosion) {
            std::rethrow_exception(std::current_exception());
        }
        domain = e.record().text;
        return std::nullopt;
    }
}

/// The failure of a step that found no pass: the domain that was left, if one was.
[[noreturn]] inline void priv_fail_step(const std::string &domain) {
    if (!domain.empty()) {
        CORA_FAIL(Error::out_of_domain,
                  "no step size keeps the adaptive algorithm in the domain: " + domain +
                      " (or the start set already leaves it)");
    }
    CORA_FAIL(Error::not_converged, "the step of the adaptive algorithm did not converge");
}


// One step ----------------------------------------------------------------------------------------

template <class State, class Pass, class Tune>
State priv_adaptive_step(const Tune &c, const State &st) {
    const double t_final = c.t_final;
    // the finite horizon from the gain of the step before, and the step size of the first pass
    const ExactTime rem = ExactTime(t_final) - st.t;
    const double zetaphi = c.zeta_phi[std::size_t(std::min(st.minorder, 2))];
    const double fh = st.finitehorizon * ((1 + st.varphi) - zetaphi);
    double h0 = fh;
    bool last = false, first = false;
    if (st.i == 1) {
        h0 = t_final * 0.01;
        first = true;
    } else if (rem < ExactTime(st.time_step)) {
        h0 = rem.rat_up();
        last = true;
    } else if (priv_within_tol(fh, st.time_step, numerics::kHorizonMatch)) {
        h0 = st.finitehorizon * 1.1;
    }
    // the state the step starts from (the tensor order of the first step, the gain of the second)
    const State st0 = c.start(st, last);

    // CORA's while true: a pass at the step size, halved where it fails
    StepLoop<State, Pass> L{st0,   h0,  h0,  st.err_adm_horizon, 1, last, first,
                            false, 0.0, 0.0, std::nullopt};
    std::optional<Pass> final_pass;
    std::string domain; // why the last pass that left the domain of the dynamics did
    for (int fuel = 0; fuel < c.fuel && !final_pass; ++fuel) {
        const std::optional<Pass> P = priv_run_in_domain<Pass>(
            [&] { return c.run_pass(L.st, L.time_step, L.err_adm); }, domain);
        if (!P) {
            // ~Lconverged: halve
            L.finitehorizon = 0.5 * L.time_step;
            L.time_step = 0.5 * L.time_step;
            L.err_adm = L.st.err_adm_horizon;
            continue;
        }
        // the first run tunes the step size, the second (or the only) one ends the step
        if (L.run == 1 && !L.last_step) {
            StepLoop<State, Pass> next = priv_horizon_run(c, L, *P);
            if (next.run == 0) {
                next.run = 1;
            } else if (next.time_step <= next.finitehorizon &&
                       next.finitehorizon <= next.time_step) {
                next.run = next.run + 1;
                next.equal_horizon = true;
                next.time_step = next.time_step * c.decr_factor;
            } else {
                next.run = next.run + 1;
            }
            L = std::move(next);
        } else {
            L = priv_finish_run(c, L, *P);
            final_pass = *P;
        }
    }
    // a loop that ran out of fuel is no step
    if (!final_pass) {
        priv_fail_step(domain);
    }

    // the sets of the step: those of the horizon where the step size equals it
    const std::pair<double, Pass> F =
        L.equal_horizon && L.horizon ? *L.horizon : std::make_pair(L.time_step, *final_pass);
    State next = L.st;
    next.i = st.i + 1;
    next.t = st.t + F.first;
    next.R = F.second.Rtp;
    next.Rti = F.second.Rti;
    next.time_step = F.first;
    next.steps.insert(next.steps.begin(), F.first);
    return next;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
