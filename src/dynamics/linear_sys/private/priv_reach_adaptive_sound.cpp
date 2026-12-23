// priv_reach_adaptive_sound - adaptive sound reach of a linear system within an error bound [1]
//
// The steps of priv_verify_zonotope_step on a grid of 2^N cells: level i has the step size T / 2^i,
// a halving, which rounds nothing, and its enclosures are computed once. A trial is a step and its
// error; too large, and the step is halved; with room for twice the error, the next step doubles
// where it is aligned. The error is that of [1, Alg. 2] read off the set in the outputs: twice the
// spans of the linear combination, twice the box of the curvature and rounding, the input's share
// of the step, the input's later orders so far (within half the bound) and the bound of the
// reduction (a quarter of it). A trial is refused unless every comparison with a bound holds, so a
// NaN refuses it. No term is skipped, also where it is zero.
//
// Syntax:
//           auto steps = priv_reach_adaptive_sound(stepper, options);
//
// Inputs:
//           stepper - the steps of the system
//           options - the horizon, the error bound, the levels, the cells that need no sets and the
//                     largest number of trials
//
// Outputs:
//           steps - the steps in order, each with its error and its output sets; none if a step of
//                   the finest level exceeds the bound or has no enclosure, the trials ran out or a
//                   scale of A is not positive
//
// See also: priv_verify_zonotope_step, priv_verify_ra_zonotope
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_adaptive.m
// CORALean: ContDynamics/LinearSys/Operations/ReachAdaptiveSoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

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


// Norms -------------------------------------------------------------------------------------------

/// x halved k times.
double aux_half_pow(int k, double x) {
    for (int i = 0; i < k; ++i) {
        x = lean_half(x);
    }
    return x;
}

/// normUp: the 2-norm of v.
double aux_norm(const Vec &v) {
    return std::sqrt(lean_sum(int64_t(v.size()), [&](int64_t i) {
        const double a = lean_absolute(v[std::size_t(i)]);
        return a * a;
    }));
}

/// step_adaptiveBoxOut: |C| x, a box of radius x seen in the outputs.
Vec aux_box_out(const VerifyZonoSystem &sys, const Vec &x) {
    Vec out(sys.q);
    for (int64_t i = 0; i < sys.q; ++i) {
        out[i] = lean_sum(sys.n, [&](int64_t l) {
            return lean_absolute(sys.C[std::size_t(i * sys.n + l)]) * x[l];
        });
    }
    return out;
}

/// The 2-norm of twice the box |C| x.
double aux_twice_box_norm(const VerifyZonoSystem &sys, const Vec &x) {
    Vec v = aux_box_out(sys, x);
    for (double &a : v) {
        a = a + a;
    }
    return aux_norm(v);
}

/// step_adaptiveOutputNorm: a bound of ||C||_2, the smaller of the Frobenius norm and
/// sqrt(||C||_1 ||C||_inf).
double aux_output_norm(const VerifyZonoSystem &sys) {
    auto c = [&](int64_t i, int64_t l) { return sys.C[std::size_t(i * sys.n + l)]; };
    const double fro = lean_sum(sys.q, [&](int64_t i) {
        return lean_sum(sys.n, [&](int64_t l) { return c(i, l) * c(i, l); });
    });
    const double n1 = lean_max_over(sys.n, [&](int64_t l) {
        return lean_sum(sys.q, [&](int64_t i) { return lean_absolute(c(i, l)); });
    });
    const double ninf = lean_max_over(sys.q, [&](int64_t i) {
        return lean_sum(sys.n, [&](int64_t l) { return lean_absolute(c(i, l)); });
    });
    return lean_minimum(std::sqrt(fro), std::sqrt(n1 * ninf));
}

/// MatExp.normUpperBound: the largest row sum of |A|.
double aux_state_norm(const VerifyZonoSystem &sys) {
    const Vec A = sys.A.data();
    return lean_maximum(0.0, lean_max_over(sys.n, [&](int64_t i) {
                            return lean_sum(sys.n, [&](int64_t j) {
                                return lean_absolute(A[std::size_t(i * sys.n + j)]);
                            });
                        }));
}


// The bounds --------------------------------------------------------------------------------------

/// The bounds of a run: that of the reduction at the horizon in the outputs (red, zero without a
/// varying input) and in the state space (bmax), and the first trial's level.
struct Bounds {
    double red = 0, bmax = 0;
    int first_level = 0;
};

/// Whether the input varies: some entry of [B GU] is not zero.
bool aux_varies(const Vec &MU) {
    return !std::all_of(MU.begin(), MU.end(), [](double x) { return lean_absolute(x) <= 0; });
}

/// The coarsest level with ||A||_inf dt <= 1, a guess that the trials correct; N if there is none.
int aux_first_level(const VerifyZonoSystem &sys, const AdaptiveSoundOptions &opt) {
    const double nu = aux_state_norm(sys) * opt.t_final;
    for (int i = 0; i < opt.levels; ++i) {
        if (aux_half_pow(i, nu) <= 1.0) {
            return i;
        }
    }
    return opt.levels;
}

Bounds aux_bounds(const VerifyZonotopeStepper &stepper, const AdaptiveSoundOptions &opt) {
    Bounds b;
    b.red = aux_varies(stepper.input_generators()) ? lean_half(lean_half(opt.error)) : 0.0;
    b.bmax = b.red / aux_output_norm(stepper.system());
    b.first_level = aux_first_level(stepper.system(), opt);
    return b;
}


// The error of a step -----------------------------------------------------------------------------

/// step_adaptiveStopError: the error of the set at the end that is not kept, twice its box past b.
double aux_stop_error(const VerifyZonoSystem &sys, const VerifyZonoStepResult &r) {
    Vec past(sys.n);
    for (int64_t l = 0; l < sys.n; ++l) {
        past[l] = r.stop.r[l] - r.state.b[l];
    }
    return aux_twice_box_norm(sys, past);
}

/// step_adaptiveIntervalError: the error of the set over the step that is not kept, per output
/// twice the spans of the linear combination, twice the box past b, and the input's share of the
/// step.
double aux_interval_error(const VerifyZonoSystem &sys, const VerifyZonoStepResult &r,
                          const VerifyZonoSets &S) {
    Vec y(sys.n), x(sys.q);
    for (int64_t l = 0; l < sys.n; ++l) {
        const double z = S.Z.r[l] - r.state.b[l];
        y[l] = (z + z) + r.share_rows[l];
    }
    const Vec box = aux_box_out(sys, y);
    for (int64_t i = 0; i < sys.q; ++i) {
        // the spans are the generators m to 2m - 1 of the image
        double d = 0, g = 0;
        for (int64_t j = sys.m; j < 2 * sys.m; ++j) {
            d = d + lean_absolute(S.Y.G[std::size_t(j)][i]);
        }
        for (const Vec &gen : r.share_gens) {
            g = g + lean_absolute(lean_sum(sys.n, [&](int64_t l) {
                    return sys.C[std::size_t(i * sys.n + l)] * gen[l];
                }));
        }
        x[i] = ((d + d) + box[i]) + g;
    }
    return aux_norm(x);
}


// The trials --------------------------------------------------------------------------------------

/// Where the reach stands: the next cell, the level to try, the trials left, the share of the
/// horizon behind it, the state and the error that the steps so far keep.
struct Position {
    int64_t cell = 0;
    int level = 0;
    int64_t trials = 0;
    double share = 0;
    VerifyZonoState state;
    double kept = 0;
};

/// An accepted trial: the step, the state and the kept error after it, and whether twice its error
/// fits.
struct Trial {
    AdaptiveSoundStep step;
    VerifyZonoState state;
    double share = 0, kept = 0;
    bool room = true;
};

/// step_adaptiveFull: whether the step over the cells [j, j + w] needs its sets.
bool aux_full(const std::vector<CellStretch> &skip, int64_t j, int64_t w) {
    return std::none_of(skip.begin(), skip.end(),
                        [&](const CellStretch &s) { return s[0] <= j && j + w <= s[1]; });
}

/// step_adaptiveTrial: a step at the level of the position; none if it has no enclosure, the kept
/// error exceeds its share of half the bound, or an error exceeds the bound.
std::optional<Trial> aux_trial(VerifyZonotopeStepper &stepper, const AdaptiveSoundOptions &opt,
                               const Bounds &bounds, const Position &at) {
    const VerifyZonoSystem &sys = stepper.system();
    const VerifyZonoStepCache *L = stepper.level(aux_half_pow(at.level, opt.t_final), true, false);
    if (!L) {
        return std::nullopt;
    }
    const double budget = aux_half_pow(at.level, bounds.bmax);
    std::optional<VerifyZonoStepResult> r = stepper.advance(*L, budget, at.state);
    if (!r) {
        return std::nullopt;
    }
    Trial t;
    // the kept error, within its share of the horizon
    t.share = at.share + aux_half_pow(at.level, 1.0);
    t.kept = at.kept + aux_twice_box_norm(sys, r->share_rows);
    const double reduced = bounds.red * t.share;
    if (!(t.kept <= lean_half(opt.error) * t.share)) {
        return std::nullopt;
    }
    // the error of the set at the end of the step
    const double end = (aux_stop_error(sys, *r) + t.kept) + reduced;
    if (!(end <= opt.error)) {
        return std::nullopt;
    }
    t.step = {at.cell, int64_t(1) << (opt.levels - at.level), L->dt, budget, end, end, {}};
    // the error of the set over the step, with the error kept before it
    if (aux_full(opt.skip, at.cell, t.step.width)) {
        VerifyZonoSets S = stepper.output_sets(*L, at.state, *r);
        const double e = aux_interval_error(sys, *r, S);
        t.step.error = (e + at.kept) + reduced;
        if (!(t.step.error <= opt.error)) {
            return std::nullopt;
        }
        t.room = t.step.error + e <= opt.error;
        t.step.sets.emplace(std::move(S.Y), std::move(S.Ye));
    }
    t.state = std::move(r->state);
    return t;
}

/// The first accepted trial from the position, whose level grows with every failed one; none if the
/// finest level fails, the trials are spent or a scale of A is not positive.
std::optional<Trial> aux_accepted_trial(VerifyZonotopeStepper &stepper,
                                        const AdaptiveSoundOptions &opt, const Bounds &bounds,
                                        Position &at) {
    for (; stepper.scales_ok() && at.trials > 0 && at.level <= opt.levels; ++at.level) {
        --at.trials;
        if (std::optional<Trial> t = aux_trial(stepper, opt, bounds, at)) {
            return t;
        }
    }
    return std::nullopt;
}

/// The step of an accepted trial and the position after it: a step with room is followed by one of
/// twice its size where that starts at a multiple of itself.
void aux_accept(Position &at, Trial &t, std::vector<AdaptiveSoundStep> &steps) {
    at.cell += t.step.width;
    if (t.room && at.level > 0 && at.cell % (2 * t.step.width) == 0) {
        --at.level;
    }
    at.share = t.share;
    at.state = std::move(t.state);
    at.kept = t.kept;
    steps.push_back(std::move(t.step));
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<std::vector<AdaptiveSoundStep>>
priv_reach_adaptive_sound(VerifyZonotopeStepper &stepper, const AdaptiveSoundOptions &options) {
    // 1. the bounds of the reduction, the start with the first trial's level, no steps yet
    const Bounds bounds = aux_bounds(stepper, options);
    Position at{0, bounds.first_level, options.max_trials, 0.0, stepper.initial_state(), 0.0};
    std::vector<AdaptiveSoundStep> steps;
    // 2. step by step until the horizon
    while (at.cell < int64_t(1) << options.levels) {
        // a. trials at the start of the step, halved until one is accepted
        std::optional<Trial> t = aux_accepted_trial(stepper, options, bounds, at);
        // b. none: a step of the finest level failed, the trials ran out or a scale is not positive
        if (!t) {
            return std::nullopt;
        }
        // c. the step is kept, the next one starts at its end
        aux_accept(at, *t, steps);
    }
    // 3. the steps in order
    return steps;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
