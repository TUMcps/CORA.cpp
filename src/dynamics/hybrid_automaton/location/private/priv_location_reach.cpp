// priv_location_reach - the reachable sets of one location and its jumps
//
// The flow runs step by step with the algorithm of the location (alg.flow) until a time-interval
// set leaves the invariant or t_final is reached: the steps of dt that fit, then a shorter one from
// the last time-point set, so that the sets cover the horizon. A linear flow x' = A x + B u + c
// runs as x' = A x + u with the input set B U + c, a LinParamSys flow with the center of its input
// set as the constant input. Every time-interval set is checked against the specifications whose
// time window meets the times of the set (for a window of one instant at a step, the time-point set
// there); a violation ends the analysis, and so does a flow of one's own that ends before t_final
// where there is something to check (the branch is not completed). A start set at t_final, or in an
// empty invariant, is checked itself. The guards that the sets meet are intersected and each
// intersection is mapped by its reset. A start time [t0, t1] computes from t0 and widens the times
// of the sets by t1 - t0. A set with NaN or an infinite entry is Error::reach_set_explosion.
//
// Syntax:
//           out = priv_location_reach(loc, index, R0, t_start, t_final, U, dt, alg, specs, final);
//
// Inputs:
//           loc - the location
//           index - the number of the location
//           R0 - the initial set (a zonotope or a bundle)
//           t_start - the start times [t0, t1]
//           t_final - the time horizon
//           U - the input set of the flow's B, optional
//           dt - the step size of the location
//           alg - the algorithm (the flows, the guard intersection)
//           specs - the specifications active in the location
//           final - locations that are not entered
//
// Outputs:
//           out - the reachable sets R, the jumps, and whether the specifications held (ok)
//
// See also: priv_pot_int, priv_pin_crossing, priv_guard_intersect, HybridAutomaton::reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       09-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@location/reach.m
// CORALean: HybridDynamics/Operations/LocationReachFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/poly_nonlinear_reach.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/progress.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_float_step.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The flow ----------------------------------------------------------------------------------------

/// The steps of the location by its flow algorithm: one stepper per zonotope of a bundle for the
/// built-in linear ones, a single zonotope for the others; a flow of one's own runs its start
/// (on a LinearSys as x' = A x + u with u in B U + c).
class BundleSteps {
  public:
    BundleSteps(const Location &loc, const Set &R0, const std::optional<Zonotope> &U,
                const Zonotope &U_state, double dt, const alg::FlowAlgorithm &flow, double horizon)
        : start_(priv_zonotopes(R0)), dt_(dt) {
        if (const auto *sys = std::get_if<NonlinearSys>(&loc.flow())) {
            init_nonlinear(*sys, R0, U, flow, horizon);
            return;
        }
        if (const auto *sys = std::get_if<LinearSys>(&loc.flow())) {
            init_linear(*sys, U_state, flow, horizon);
            return;
        }
        // a LinParamSys: the input without its center, which is the constant input
        const auto &sys = std::get<LinParamSys>(loc.flow());
        const auto *lp = flow.get<alg::LinParamStandard>();
        if (lp == nullptr) {
            init_own(sys, U, flow, horizon);
            return;
        }
        param_alg_ = *lp;
        param_alg_->time_step = dt;
        // a location needs the sets at the ends of the steps
        param_alg_->comp_time_point = true;
        const int64_t m = sys.B() ? sys.input_dim() : 1;
        const Tensor &c = sys.c();
        Zonotope Uc = U ? *U : Zonotope(c.zeros_like({m}), c.zeros_like({0, m}));
        const Tensor u_trans = Uc.center();
        Uc = Uc - Uc.center();
        mappings_.emplace(priv_mappings(sys, Uc, u_trans, *param_alg_));
    }

    /// The time-interval set of the next step, time_point() is then its end; none if the flow
    /// ended by itself.
    std::optional<Set> next() {
        // polynomial zonotopes first, then the zonotopes of the nonlinear and linear flows
        if (poly_) {
            Poly &f = *poly_;
            poly_step_ = std::visit(
                [&](const auto &a) {
                    return poly_step_ ? f.sys->post(*poly_step_, f.U, a)
                                      : f.sys->init_reach(f.start, f.U, a);
                },
                f.alg);
            return poly_step_->time_interval;
        }
        // a nonlinear flow on a zonotope: init for the first step, post for the others
        if (nonlinear_) {
            const Nonlinear &f = *nonlinear_;
            step_ =
                step_ ? f.sys->post(*step_, f.U, f.alg) : f.sys->init_reach(start_[0], f.U, f.alg);
            return step_->time_interval;
        }
        if (float_run_) {
            return float_run_->next();
        }
        if (own_) {
            return next_own();
        }
        // the linear flows step every zonotope of the bundle
        std::vector<Zonotope> parts;
        parts.reserve(start_.size());
        if (!mappings_) {
            for (StandardSoundSteps &s : sound_) {
                parts.push_back(s.next());
            }
            for (StandardSteps &s : steps_) {
                parts.push_back(s.next());
            }
            return priv_bundle(std::move(parts));
        }
        // a LinParamSys: the first step of each zonotope, then the next ones
        if (param_.empty()) {
            // F times the first zonotope of a bundle is added to every one
            const Zonotope curvature = mappings_->correction * start_.front();
            for (const Zonotope &Z : start_) {
                param_.push_back(priv_first_step(Z, curvature, *mappings_, *param_alg_));
            }
        } else {
            for (LinParamStep &step : param_) {
                step = priv_next_step(step, *param_alg_);
            }
        }
        // the time-interval sets of the zonotopes as one bundle
        for (const LinParamStep &step : param_) {
            parts.push_back(step.time_interval);
        }
        return priv_bundle(std::move(parts));
    }

    /// The set at the start of the next step (the initial set before the first).
    Set time_point() const {
        if (poly_) {
            return poly_step_ ? poly_step_->time_point : poly_->start;
        }
        if (nonlinear_) {
            return step_ ? step_->time_point : start_[0];
        }
        if (float_run_) {
            return float_run_->time_point();
        }
        if (own_) {
            return own_step_ ? own_step_->time_point : own_->initial();
        }
        // the linear flows: the time points of the zonotopes as one bundle
        std::vector<Zonotope> parts;
        parts.reserve(start_.size());
        if (!mappings_) {
            for (const StandardSoundSteps &s : sound_) {
                parts.push_back(s.time_point());
            }
            for (const StandardSteps &s : steps_) {
                parts.push_back(s.time_point());
            }
        } else if (param_.empty()) {
            parts = start_;
        } else {
            for (const LinParamStep &step : param_) {
                parts.push_back(*step.time_point);
            }
        }
        return priv_bundle(std::move(parts));
    }

  private:
    /// A nonlinear flow, its input set and its algorithm.
    struct Nonlinear {
        const NonlinearSys *sys;
        std::optional<Zonotope> U;
        alg::Linearization alg;
    };

    /// A nonlinear flow on polynomial zonotopes, its input set, algorithm and start set.
    struct Poly {
        const NonlinearSys *sys;
        std::optional<Zonotope> U;
        alg::PolyNonlinearReach alg;
        PolyZonotope start;
    };

    /// A nonlinear flow: alg::Polynomialization, or alg::Linearization on polynomial zonotopes or
    /// on one zonotope; else the flow's own start.
    void init_nonlinear(const NonlinearSys &sys, const Set &R0, const std::optional<Zonotope> &U,
                        const alg::FlowAlgorithm &flow, double horizon) {
        const auto *poly = flow.get<alg::Polynomialization>();
        const auto *lin = flow.get<alg::Linearization>();
        // polynomial zonotopes: alg "poly" by choice, alg "lin" for a polynomial start set
        if (poly != nullptr || (lin != nullptr && R0.is<PolyZonotope>())) {
            alg::PolyNonlinearReach poly_alg =
                poly != nullptr ? alg::PolyNonlinearReach(*poly) : alg::PolyNonlinearReach(*lin);
            std::visit([&](auto &a) { a.time_step = dt_; }, poly_alg);
            // the polynomial start set and the algorithm chosen above
            poly_ = {&sys, U, poly_alg, R0.as<PolyZonotope>()};
            return;
        }
        if (lin == nullptr) {
            init_own(sys, U, flow, horizon);
            return;
        }
        if (start_.size() != 1) {
            CORA_FAIL(Error::not_supported,
                      "a nonlinear flow starts from one zonotope, not a bundle; enclose "
                      "the guard intersections with a single method");
        }
        nonlinear_ = {&sys, U, *lin};
        nonlinear_->alg.time_step = dt_;
    }

    /// A linear flow: alg::Standard by the float steps (linear_step = coralean) on a single
    /// zonotope, else its proven steps on every zonotope they can read; else the flow's own start.
    void init_linear(const LinearSys &sys, const Zonotope &U_state, const alg::FlowAlgorithm &flow,
                     double horizon) {
        const auto *standard = flow.get<alg::Standard>();
        // x' = A x + u with u in B U + c
        canonical_.emplace(sys.A(), sys.A().eye_like());
        if (standard == nullptr) {
            init_own(*canonical_, U_state, flow, horizon);
            return;
        }
        // the float step with an input set on a single zonotope, window by window
        if (standard->linear_step == alg::LinearStep::coralean) {
            if (start_.size() != 1) {
                CORA_FAIL(Error::not_supported,
                          "linear_step = coralean starts from one zonotope, not a "
                          "bundle");
            }
            float_stepper_ = std::make_unique<FloatStepper>(sys.A(), dt_, standard->taylor_terms);
            if (!float_stepper_->admissible()) {
                CORA_FAIL(Error::wrong_value,
                          "no Taylor order admits the step; shorten the time step");
            }
            float_run_.emplace(float_stepper_->run(U_state, start_[0], standard->zonotope_order));
            return;
        }
        // the proven steps of each zonotope where they can read it, else the recurrence
        std::optional<InputSolution> in;
        for (const Zonotope &Z : start_) {
            if (priv_standard_sound_applies(*canonical_, Z, U_state)) {
                sound_.emplace_back(*canonical_, Z, U_state, dt_, horizon, standard->zonotope_order,
                                    standard->curvature);
                continue;
            }
            if (!in) {
                in = canonical_->input_solution(U_state, dt_, standard->taylor_terms);
            }
            steps_.emplace_back(Z, (canonical_->A() * dt_).expm(),
                                canonical_->correction_matrix_state(dt_, standard->taylor_terms),
                                *in, standard->zonotope_order);
        }
    }

    /// A flow of one's own (or a built-in algorithm the location has no steps of its own for): its
    /// start on the flow from a single zonotope, with the input set U.
    template <class Sys>
    void init_own(const Sys &sys, const std::optional<Zonotope> &U, const alg::FlowAlgorithm &flow,
                  double horizon) {
        // one zonotope, the problem that the steps refer to, then the steps
        if (start_.size() != 1) {
            CORA_FAIL(Error::not_supported,
                      "the flow " + flow.name() +
                          " starts from one zonotope, not a bundle or a polynomial zonotope");
        }
        // the problem lives as long as the steps that refer to it
        own_problem_ = std::make_unique<ReachProblem<>>(
            ReachProblem<>{.initial_set = start_[0], .input_set = U, .t_final = horizon});
        own_ = flow.start(sys, *own_problem_, dt_);
        own_name_ = flow.name();
    }

    /// The next step of a flow of one's own: its set over the step, which must be a step of dt.
    std::optional<Set> next_own() {
        // the step, which needs a set over it and the length dt
        own_step_ = own_->next();
        if (!own_step_) {
            return std::nullopt;
        }
        if (!own_step_->time_interval) {
            CORA_FAIL(Error::not_supported,
                      "the flow " + own_name_ +
                          " gives no set over its steps (time_interval), which a location needs");
        }
        if (own_step_->length > 0 && !within_tol(own_step_->length, dt_, numerics::kTimeRound)) {
            CORA_FAIL(Error::not_supported, "the flow " + own_name_ +
                                                " took a step of another length than the "
                                                "time_step of the location");
        }
        return Set(*own_step_->time_interval);
    }

    // the zonotopes of the start set and the step size, then the state of each kind of flow
    std::vector<Zonotope> start_;
    double dt_;
    std::optional<Poly> poly_;
    std::optional<PolyNonlinearStep> poly_step_;
    std::optional<Nonlinear> nonlinear_;
    std::optional<NonlinearStep> step_;
    std::vector<StandardSoundSteps> sound_; // one per zonotope of a bundle that they can read
    std::vector<StandardSteps> steps_;
    std::optional<alg::LinParamStandard> param_alg_;
    std::optional<LinParamMappings> mappings_;
    std::vector<LinParamStep> param_;
    // a flow of one's own: the canonical system and the problem its steps refer to, and its steps
    std::unique_ptr<FloatStepper> float_stepper_;
    std::optional<FloatStepper::Run> float_run_;
    std::optional<LinearSys> canonical_;
    std::unique_ptr<ReachProblem<>> own_problem_;
    std::optional<alg::Steps<>> own_;
    std::optional<alg::Step<>> own_step_;
    std::string own_name_;
};


// The sets of the location ------------------------------------------------------------------------

/// The set at the end of step k of the branch, or at its start (k = 0), if the window of the
/// specification is the one instant of that set; else the set over the step k.
const Set &aux_checked_set(const ReachSet<Set> &R, std::size_t k, const Specification &spec,
                           double widen) {
    const std::optional<TimeSpan> &window = spec.time();
    // an uncertain start time makes the time of a time-point set uncertain too
    if (!window || window->first < window->second || widen > 0) {
        return R.time_interval[k];
    }
    for (const std::size_t j : {k, k + 1}) {
        if (within_tol(window->first, R.time_point_times[j][0])) {
            return R.time_point[j];
        }
    }
    return R.time_interval[k];
}

/// Whether every specification holds over the last step of the branch, the times of the sets
/// widened by `widen`; outside its time window a specification holds.
bool aux_specs_hold(const std::vector<Specification> &specs, const ReachSet<Set> &R, double widen) {
    const std::size_t k = R.time_interval.size() - 1;
    const TimeRange &t = R.time_interval_times[k];
    for (const Specification &spec : specs) {
        if (!spec.check(aux_checked_set(R, k, spec, widen), TimeSpan{t[0], t[1] + widen})) {
            return false;
        }
    }
    return true;
}

/// Whether every specification holds for the start set, which stays at its times alone.
bool aux_specs_hold_at_start(const std::vector<Specification> &specs, const Set &R0,
                             const TimeRange &t_start) {
    for (const Specification &spec : specs) {
        if (!spec.check(R0, TimeSpan{t_start[0], t_start[1]})) {
            return false;
        }
    }
    return true;
}


// The continuous part -----------------------------------------------------------------------------

/// The sizes of the steps of a stay: `whole` steps of dt, then a shorter one of `rest` (0: none).
struct StayGrid {
    int whole;
    double rest;
};

/// The steps that cover [t0, t_final]; a rest of rounding size is none.
StayGrid aux_grid(double t0, double t_final, double dt) {
    const int whole = static_cast<int>(std::floor((t_final - t0) / dt + numerics::kStepCount));
    const double rest = t_final - (t0 + static_cast<double>(whole) * dt);
    return {whole, rest > numerics::kStepCount * dt ? rest : 0.0};
}

/// The continuous part: the sets from the start times until they leave the invariant or reach
/// t_final; false in the second member if a specification is violated (the sets end with the
/// violating one).
std::pair<ReachSet<Set>, bool> aux_flow(const Location &loc, int64_t index, const Set &R0,
                                        const TimeRange &t_start, double t_final,
                                        const std::optional<Zonotope> &U, const Zonotope &U_state,
                                        double dt, const alg::HybridStandard &alg,
                                        const std::vector<Specification> &specs) {
    // a set with NaN would leave the invariant and miss every guard, and end the flow unnoticed
    priv_check_finite(*R0);
    const double t0 = t_start[0], widen = t_start[1] - t_start[0];
    ReachSet<Set> R;
    R.location = index;
    R.time_point.push_back(R0);
    R.time_point_times.push_back({t0, t0});
    // t_start = t_final or an empty invariant leave the start set alone
    const StayGrid grid = aux_grid(t0, t_final, dt);
    if (grid.whole + (grid.rest > 0 ? 1 : 0) <= 0 || priv_region_empty(loc.invariant())) {
        return {R, aux_specs_hold_at_start(specs, R0, t_start)};
    }
    const alg::FlowAlgorithm flow = priv_flow_of(loc, index, alg);
    std::optional<BundleSteps> step;
    // without the time-point swap the invariant test is the row test
    const auto *inv = std::get_if<Polytope>(&loc.invariant());
    const bool rows = inv != nullptr && !alg.time_point_swap;
    for (const std::size_t k : progress(grid.whole + (grid.rest > 0 ? 1 : 0), "steps")) {
        // the steps of dt from the start set, the shorter last one from the last time point
        const bool shorter = k == std::size_t(grid.whole);
        if (shorter) {
            step.emplace(loc, R.time_point.back(), U, U_state, grid.rest, flow, grid.rest);
        } else if (k == 0) {
            step.emplace(loc, R0, U, U_state, dt, flow, t_final - t0);
        }
        // one step: the enclosure of [t_k, t_k+1], then the set at t_k+1
        std::optional<Set> next = step->next();
        if (!next) {
            // the flow ended by itself: nothing is known of the rest of the horizon
            R.completed = false;
            return {R, specs.empty()};
        }
        const Set ti = std::move(*next);
        const double t_end = shorter ? t_final : t0 + static_cast<double>(k + 1) * dt;
        R.time_interval.push_back(ti);
        R.time_interval_times.push_back({t0 + static_cast<double>(k) * dt, t_end});
        R.time_point.push_back(step->time_point());
        R.time_point_times.push_back({t_end, t_end});
        priv_check_finite(*ti);
        priv_check_finite(*R.time_point.back());
        if (!aux_specs_hold(specs, R, widen)) {
            return {R, false};
        }
        // the set has left the invariant (a row of it lies strictly beyond the set)
        if (rows ? !priv_may_meet(inv->constraints(), ti) : !priv_meets(loc.invariant(), ti)) {
            break;
        }
    }
    return {R, true};
}


// The specifications ------------------------------------------------------------------------------

/// The image of the guard intersection under the reset. With `dense`, W Rg + {w} adds the point {w}
/// as a zonotope with a zero generator per state, for a zonotope and a reset without input.
Set aux_reset(const Reset &r, const Set &S, const std::optional<Zonotope> &U, bool dense) {
    const auto *linear = std::get_if<LinearReset>(&r);
    if (!linear) {
        return reset_evaluate(r, *S, U);
    }
    const LinearReset &reset = *linear;
    if (!dense || !S.is<Zonotope>() || reset.B()) {
        return reset.evaluate(S, U);
    }
    const Zonotope image = S.as<Zonotope>().linear_map(reset.A());
    const Tensor w = reset.c() ? *reset.c() : image.center().zeros_like();
    const int64_t n = w.shape()[0];
    return image.plus(Zonotope(w, w.zeros_like({n, n})));
}

/// Whether a set may meet the invariant: the generic test of the pair for a polytope, the interval
/// evaluation for a level set.
bool aux_meets_invariant(const Location &loc, const Set &S) {
    if (const auto *P = std::get_if<Polytope>(&loc.invariant())) {
        return is_intersecting(*P, S);
    }
    return std::get<LevelSet>(loc.invariant()).is_intersecting(*S);
}

/// The input 0 of a location: a point zonotope of the input dimension.
Zonotope aux_zero_input(const Location &loc) {
    const int64_t m = loc.input_dim();
    return Zonotope(loc.c().zeros_like({m}), loc.c().zeros_like({0, m}));
}

/// The jumps of the location: the intersection of each crossing of a guard with the sets, mapped by
/// the reset of its transition; the times of a crossing widened by `widen`.
std::vector<GuardJump> aux_jumps(const Location &loc, int64_t index, const GuardHits &hits,
                                 const ReachSet<Set> &R, const Zonotope &U_state,
                                 const std::optional<Zonotope> &U, const alg::HybridStandard &alg,
                                 double widen) {
    std::vector<GuardJump> jumps;
    // the sets of alg::Polynomialization are polynomial zonotopes
    const bool polynomial = priv_flow_of(loc, index, alg).get<alg::Polynomialization>() != nullptr;
    // without the time-point swap the intervals of the enclosures are dense
    const bool dense = !alg.time_point_swap;
    for (const GuardIntersection &g :
         priv_guard_intersect(loc, hits, R, U_state, alg.guard_intersect, alg.check_flow, dense)) {
        const Transition &trans = loc.transitions()[std::size_t(g.transition)];
        const std::vector<TimeRange> &times =
            hits.time_point ? R.time_point_times : R.time_interval_times;
        const TimeRange time{times[std::size_t(g.first)][0], times[std::size_t(g.last)][1] + widen};
        // the zonotope of a guard intersection is turned back into a polynomial zonotope
        const Set before =
            polynomial && g.set.is<Zonotope>() ? Set(PolyZonotope(g.set.as<Zonotope>())) : g.set;
        jumps.push_back({aux_reset(trans.reset(), before, U, dense), trans.target(), time});
    }
    return jumps;
}

/// Widens the end of every time of the sets by `widen`.
void aux_widen_times(ReachSet<Set> &R, double widen) {
    for (TimeRange &t : R.time_point_times) {
        t[1] += widen;
    }
    for (TimeRange &t : R.time_interval_times) {
        t[1] += widen;
    }
}

/// The jumps out of the location through every guard that the sets meet; a hyperplane that every
/// run crosses at a step is read at the time point there (time_point_swap).
std::vector<GuardJump> aux_leave(const Location &loc, int64_t index, const ReachSet<Set> &R,
                                 const std::vector<int64_t> &final_locations,
                                 const Zonotope &U_state, const std::optional<Zonotope> &U,
                                 const alg::HybridStandard &alg, double widen) {
    const GuardHits hits = priv_pot_int(loc, R, final_locations);
    if (alg.time_point_swap) {
        if (const auto pinned = priv_pin_crossing(loc, R, hits, U_state, alg.check_flow)) {
            return aux_jumps(loc, index, pinned->hits, pinned->R, U_state, U, alg, widen);
        }
    }
    return aux_jumps(loc, index, hits, R, U_state, U, alg, widen);
}

/// The default algorithm of a nonlinear, a linear parametric or a linear flow.
alg::FlowAlgorithm aux_default_flow(const Location &loc) {
    if (std::holds_alternative<NonlinearSys>(loc.flow())) {
        return alg::Linearization{.taylor_terms = 10};
    }
    if (std::holds_alternative<LinParamSys>(loc.flow())) {
        return alg::LinParamStandard{.taylor_terms = 10};
    }
    return alg::Standard{};
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The input set in the state space, B U + c (U none: c alone), which the flow then adds as the
/// input of the canonical system x' = A x + u; for a nonlinear flow the input set of f itself.
Zonotope priv_state_input(const Location &loc, const std::optional<Zonotope> &U) {
    // 1. a nonlinear flow takes its input set itself, f(x, u) with u in U (none: the input 0)
    if (std::holds_alternative<NonlinearSys>(loc.flow())) {
        return U ? *U : aux_zero_input(loc);
    }
    // 2. without an input set or an input matrix, the constant input c alone
    if (!U || !loc.B()) {
        return Zonotope(loc.c(), loc.c().zeros_like({0, loc.dim()}));
    }
    // 3. B U, then the constant input c
    return U->linear_map(*loc.B()) + loc.c();
}


alg::FlowAlgorithm priv_flow_of(const Location &loc, int64_t index,
                                const alg::HybridStandard &alg) {
    // 1. an algorithm that was given, else the default of the class
    return alg.flow.empty() ? aux_default_flow(loc)
                            : alg.flow[alg.flow.size() == 1 ? 0 : std::size_t(index)];
}

std::vector<Specification> priv_active_specs(const Location &loc,
                                             const std::vector<Specification> &specs) {
    // 1. all but the unsafe sets that miss the invariant
    std::vector<Specification> out;
    std::copy_if(specs.begin(), specs.end(), std::back_inserter(out), [&](const Specification &s) {
        return s.type() != SpecType::unsafe_set || aux_meets_invariant(loc, s.set());
    });
    // 2. the specifications that apply
    return out;
}


// The reach ---------------------------------------------------------------------------------------

/// The reach of one location from R0 at the times t_start up to t_final with the input set U (of
/// the flow's B), the specifications `specs` that hold there, and no jumps into final_locations.
LocationResult priv_location_reach(const Location &loc, int64_t index, const Set &R0,
                                   const TimeRange &t_start, double t_final,
                                   const std::optional<Zonotope> &U, double time_step,
                                   const alg::HybridStandard &alg,
                                   const std::vector<Specification> &specs,
                                   const std::vector<int64_t> &final_locations) {
    // 1. the input set in the state space
    const Zonotope U_state = priv_state_input(loc, U);
    // 2. the continuous part: the sets until they leave the invariant or reach t_final
    auto [R, verified] = aux_flow(loc, index, R0, t_start, t_final, U, U_state, time_step, alg,
                                  priv_active_specs(loc, specs));
    // 3. the sets, no jumps yet, and whether the specifications held
    LocationResult out{std::move(R), {}, verified};
    // 4. the analysis ends at a violation
    if (!verified) {
        return out;
    }
    // 5. an uncertain start time widens the times of the sets
    const double widen = t_start[1] - t_start[0];
    // 6. the jumps through the guards that the sets meet
    out.jumps = aux_leave(loc, index, out.R, final_locations, U_state, U, alg, widen);
    // 7. the times of the sets widened
    aux_widen_times(out.R, widen);
    // 8. the sets and the jumps
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
