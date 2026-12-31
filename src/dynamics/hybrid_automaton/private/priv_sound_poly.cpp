// priv_sound_poly - the proven hybrid reach over polynomial zonotopes, level sets and poly steps
//
// Every branch is a stay in a location from a polynomial zonotope and an uncertain start time to
// the horizon or out of the invariant, with the jumps through the guards its sets meet. A step is
// that of alg::Linearization on polynomial zonotopes (error loop, closed form) or of
// alg::Polynomialization; a guard or an invariant is a polytope or a level set. It covers automata
// of NonlinearSys flows that have a level set or a polynomial step or start set; the reason why a
// problem is not one of them is given as text. No step checks the flow at a guard and no crossing
// is pinned to a time point.
//
// Syntax:
//           bool takes = priv_takes_sound_poly(locations, problem, a);
//           std::string why = priv_sound_poly_refusal(locations, a);
//           LocationResult visit = run.visit(location, set, time, specs);
//
// Inputs:
//           locations - the locations of the automaton
//           problem - the problem of reach
//           a - its options
//           location - the index of the location of the stay
//           set - its start set
//           time - its uncertain start time
//           specs - the specifications of the location
//
// Outputs:
//           visit - the sets, the jumps and whether the specifications hold
//
// See also: priv_sound_reach, priv_sound_region, priv_reach_queue

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/PolyTubeFloat.lean
// CORALean: HybridDynamics/Operations/RegionLocationVisitFloat.lean
// CORALean: HybridDynamics/Operations/SetCrossingsFloat.lean
// CORALean: HybridDynamics/Operations/RegionReachFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/private/priv_sound_poly.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/progress.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/reduction_scope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_region.h"
#include "dynamics/hybrid_automaton/private/priv_sound_reach.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// What the theorems cover -------------------------------------------------------------------------

/// Why a transition from n states is not covered; empty if it is.
std::string aux_refused(const Transition &t, int64_t n) {
    const auto *reset = std::get_if<LinearReset>(&t.reset());
    if (t.is_instant()) {
        return "a transition is instant";
    }
    const std::vector<double> B =
        reset != nullptr && reset->B() ? reset->B()->data() : std::vector<double>{};
    if (reset == nullptr || reset->post_state_dim() != n ||
        !std::all_of(B.begin(), B.end(), [](double x) { return x == 0.0; })) {
        return "a reset is not x+ = W x + w of the same dimension";
    }
    return priv_region_refused(t.guard());
}

/// Why a location is not covered; empty if it is.
std::string aux_refused(const Location &loc, const alg::FlowAlgorithm &flow) {
    if (!std::holds_alternative<NonlinearSys>(loc.flow())) {
        return "a flow is not a NonlinearSys";
    }
    if (flow.get<alg::Linearization>() == nullptr &&
        flow.get<alg::Polynomialization>() == nullptr) {
        return "a flow is stepped by neither alg::Linearization nor alg::Polynomialization";
    }
    std::string why = priv_region_refused(loc.invariant());
    for (const Transition &t : loc.transitions()) {
        why = why.empty() ? aux_refused(t, loc.dim()) : why;
    }
    return why;
}

/// Whether the problem has a level set, a polynomial step or a polynomial start set.
bool aux_needed(const std::vector<Location> &locations, const HybridReachProblem &problem,
                const alg::HybridStandard &a) {
    bool needed = problem.initial_poly_set.has_value();
    for (std::size_t i = 0; i < locations.size(); ++i) {
        const Location &loc = locations[i];
        needed = needed || std::holds_alternative<LevelSet>(loc.invariant()) ||
                 priv_flow_of(loc, int64_t(i), a).get<alg::Polynomialization>() != nullptr;
        for (const Transition &t : loc.transitions()) {
            needed = needed || std::holds_alternative<LevelSet>(t.guard());
        }
    }
    return needed;
}


// What the steps can read -------------------------------------------------------------------------

/// Whether they can read a tensor: float64 on the CPU, no gradient asked for.
bool aux_readable(const Tensor &t) { return !t.requires_grad() && t.holds_host_doubles(); }

/// Whether they can read a tensor that may be absent.
bool aux_readable(const std::optional<Tensor> &t) { return !t || aux_readable(*t); }

/// Whether they can read a zonotope.
bool aux_readable(const Zonotope &Z) {
    return aux_readable(Z.center()) && aux_readable(Z.generators());
}

/// Whether they can read a region: the rows of a polytope; a level set has expressions alone.
bool aux_readable(const Region &region) {
    const auto *P = std::get_if<Polytope>(&region);
    return P == nullptr || (aux_readable(P->A()) && aux_readable(P->b()) && aux_readable(P->Ae()) &&
                            aux_readable(P->be()));
}

/// Whether they can read a location: its invariant, its guards and its resets.
bool aux_readable(const Location &loc) {
    return aux_readable(loc.invariant()) &&
           std::all_of(loc.transitions().begin(), loc.transitions().end(), [](const Transition &t) {
               const auto *reset = std::get_if<LinearReset>(&t.reset());
               return aux_readable(t.guard()) &&
                      (reset == nullptr || (aux_readable(reset->A()) && aux_readable(reset->B()) &&
                                            aux_readable(reset->c())));
           });
}

/// Whether they can read all data of the problem.
bool aux_readable(const std::vector<Location> &locations, const HybridReachProblem &problem) {
    const std::optional<PolyZonotope> &start = problem.initial_poly_set;
    return (!problem.initial_set || aux_readable(*problem.initial_set)) &&
           (!start || (aux_readable(start->center()) && aux_readable(start->generators()) &&
                       aux_readable(start->independent_generators()))) &&
           std::all_of(problem.input_set.begin(), problem.input_set.end(),
                       [](const Zonotope &U) { return aux_readable(U); }) &&
           std::all_of(locations.begin(), locations.end(),
                       [](const Location &loc) { return aux_readable(loc); });
}


// The stay ----------------------------------------------------------------------------------------

/// The entry of a list that holds one value for all locations or one for each.
template <class T>
const T &aux_of(const std::vector<T> &values, int64_t location) {
    return values[values.size() == 1 ? 0 : std::size_t(location)];
}

/// Tells once per reason and process that the unproven guard intersections run in place of the
/// proven reach.
void aux_warn_unproven(const std::string &why) {
    static std::mutex mutex;
    static std::set<std::string> told;
    {
        const std::scoped_lock lock(mutex);
        if (!told.insert(why).second) {
            return;
        }
    }
    warn(Warning::unsound, "the proven hybrid reach does not take this problem (" + why +
                               "); the other guard intersections run instead: their sets are not "
                               "proven (proven is false)");
}

/// One step of length h of the location from R with the error of the step before; both sets reduced
/// to zonotope_order .
PolyNonlinearStep aux_step(const NonlinearSys &sys, const std::optional<Zonotope> &U,
                           const alg::FlowAlgorithm &flow, const PolyZonotope &R,
                           const Tensor &error, double h) {
    if (const auto *poly = flow.get<alg::Polynomialization>()) {
        alg::Polynomialization a = *poly;
        a.time_step = h;
        return priv_finite_step(priv_poly_reach(sys, R, error, U, a));
    }
    alg::Linearization a = *flow.get<alg::Linearization>();
    a.time_step = h;
    a.linear_step = alg::LinearStep::closed_form;
    a.error_bound = alg::ErrorBound::loop;
    const PolyNonlinearStep s = priv_finite_step(priv_lin_reach_poly(sys, R, error, U, a));
    return {priv_poly_reduce_cora(s.time_interval, a.zonotope_order),
            priv_poly_reduce_cora(s.time_point, a.zonotope_order), s.error};
}

/// The set over a step and at its end, with the times of the step in the stay.
struct Window {
    PolyZonotope set, stop;
    double start_time = 0, stop_time = 0;
};

/// What a stay needs of its location.
struct Stay {
    const Location *loc;
    const NonlinearSys *sys;
    std::optional<Zonotope> U;
    alg::FlowAlgorithm flow;
    double dt = 0;
};

/// The stay in loc, the location of the index, with the input set and the step of its location.
Stay aux_stay(const Location &loc, int64_t location, const HybridReachProblem &problem,
              const alg::HybridStandard &a) {
    const std::optional<Zonotope> U = problem.input_set.empty()
                                          ? std::nullopt
                                          : std::optional(aux_of(problem.input_set, location));
    return {&loc, &std::get<NonlinearSys>(loc.flow()), U, priv_flow_of(loc, location, a),
            aux_of(a.time_step, location)};
}

/// The result of a stay with its start set X alone.
LocationResult aux_start(int64_t location, const PolyZonotope &X, const TimeRange &time) {
    LocationResult out;
    out.R.location = location;
    out.R.time_point.emplace_back(X);
    out.R.time_point_times.push_back(time);
    return out;
}

/// The windows from X0 up to H or out of the invariant ; a step that is
/// shorter than dt ends at H. Added to the result with the times of the run.
std::vector<Window> aux_windows(const Stay &s, const PolyZonotope &X0, const TimeRange &time,
                                double H, const std::vector<Specification> &specs,
                                LocationResult &out) {
    std::vector<Window> windows;
    ReachSet<Set> &R = out.R;
    // on while the specifications hold and the set may be in the invariant
    const auto add = [&](Window w) {
        R.time_interval.emplace_back(w.set);
        R.time_interval_times.push_back({time[0] + w.start_time, time[1] + w.stop_time});
        R.time_point.emplace_back(w.stop);
        R.time_point_times.push_back({time[0] + w.stop_time, time[1] + w.stop_time});
        windows.push_back(std::move(w));
        out.verified = priv_sound_specs_hold(specs, R);
        return out.verified && !priv_region_misses(s.loc->invariant(), windows.back().set);
    };
    // no time left: the start set alone
    if (H <= 0.0) {
        add({X0, X0, 0.0, 0.0});
        return windows;
    }
    PolyZonotope X = X0;
    Tensor error = X0.center().expand_dims(-1).zeros_like();
    const std::size_t most = std::size_t(std::ceil(H / s.dt)) + 2;
    for (const std::size_t k : progress(most, "steps")) {
        const double a = double(k) * s.dt;
        if (H <= a) {
            return windows;
        }
        const double rest = H - a;
        const bool last = rest < (1.0 - 0x1p-30) * s.dt;
        const PolyNonlinearStep next = aux_step(*s.sys, s.U, s.flow, X, error, last ? rest : s.dt);
        const double b = last ? H : double(k + 1) * s.dt;
        X = next.time_point;
        error = next.error;
        if (!add({next.time_interval, next.time_point, a, b}) || last) {
            return windows;
        }
    }
    CORA_FAIL(Error::reach_set_explosion, "the steps of the location did not reach the horizon");
}


// The jumps ---------------------------------------------------------------------------------------

/// The pairs of a followed transition and a window that may meet.
GuardHits aux_hits(const Stay &s, const std::vector<Window> &windows,
                   const std::vector<int64_t> &final_locations, bool check_flow, int split) {
    const Location &loc = *s.loc;
    GuardHits hits;
    for (std::size_t g = 0; g < loc.transitions().size(); ++g) {
        const Transition &t = loc.transitions()[g];
        const bool followed =
            std::count(final_locations.begin(), final_locations.end(), t.target()) == 0;
        for (std::size_t j = 0; followed && j < windows.size(); ++j) {
            // certainly no jump: outside of the guard, or the flow points into the invariant
            const PolyZonotope &S = windows[j].set;
            const bool inward = check_flow && priv_flow_inward(loc.invariant(), *s.sys, s.U,
                                                               t.guard(), S.zonotope(), split);
            if (!inward && !priv_region_misses(t.guard(), S, split)) {
                hits.transitions.push_back(int64_t(g));
                hits.sets.push_back(int64_t(j));
            }
        }
    }
    return hits;
}

/// W S + w.
PolyZonotope aux_image(const Transition &t, const PolyZonotope &S) {
    const auto &reset = std::get<LinearReset>(t.reset());
    const Tensor w = reset.c() ? *reset.c() : S.center().zeros_like();
    return S.linear_map(reset.A()).plus(w);
}

/// The jumps from the windows: per crossing the part in the guard after the reset, from the start
/// of its first window to the latest end.
void aux_jumps(const Stay &s, const std::vector<Window> &windows, const TimeRange &time,
               const std::vector<int64_t> &final_locations, const alg::GuardIntersect &method,
               bool check_flow, int split, LocationResult &out) {
    const GuardHits hits = aux_hits(s, windows, final_locations, check_flow, split);
    for (const GuardGroup &group : priv_guard_groups(hits)) {
        const Transition &t = s.loc->transitions()[std::size_t(group.transition)];
        const Window &first = windows[std::size_t(group.sets.front())];
        std::vector<PolyZonotope> sets;
        double stop = first.stop_time;
        for (const int64_t j : group.sets) {
            sets.push_back(windows[std::size_t(j)].set);
            stop = std::max(stop, windows[std::size_t(j)].stop_time);
        }
        const std::optional<PolyZonotope> cut = priv_region_cut(t.guard(), sets, method);
        if (cut) {
            out.jumps.push_back({Set(aux_image(t, *cut)),
                                 t.target(),
                                 {time[0] + first.start_time, time[1] + stop}});
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// What the theorems cover -------------------------------------------------------------------------

std::string priv_sound_poly_refusal(const std::vector<Location> &locations,
                                    const alg::HybridStandard &a) {
    // 1. the options of the guards
    const std::vector<alg::Enclose> &enclose = priv_enclose_of(a.guard_intersect);
    // 2. the basis flow is not covered
    if (std::count(enclose.begin(), enclose.end(), alg::Enclose::flow) > 0) {
        return "enclose has the basis flow";
    }
    // 3. the guard intersection, then every location: its flow, its regions and its transitions
    std::string why = priv_sound_method_refusal(a);
    // 4. the reason of the first location that is not covered
    for (std::size_t i = 0; i < locations.size() && why.empty(); ++i) {
        why = aux_refused(locations[i], priv_flow_of(locations[i], int64_t(i), a));
    }
    // 5. the first reason, if any
    return why;
}

bool priv_takes_sound_poly(const std::vector<Location> &locations,
                           const HybridReachProblem &problem, const alg::HybridStandard &a) {
    // 1. only a problem that asks for these steps, with Girard's reduction
    if (sets::current_reduction_scope() != nullptr || !aux_needed(locations, problem, a)) {
        return false;
    }
    // 2. whose data they read and whose theorems cover it, else with a warning
    const std::string why = aux_readable(locations, problem)
                                ? priv_sound_poly_refusal(locations, a)
                                : "data other than float64 on the CPU without a gradient";
    // 3. the warning
    if (!why.empty()) {
        aux_warn_unproven(why);
    }
    // 4. proven or not
    return why.empty();
}


// The visits --------------------------------------------------------------------------------------

LocationResult SoundPolyReach::visit(int64_t location, const Set &X0, const TimeRange &time,
                                     const std::vector<Specification> &specs) const {
    // 1. the start set at its times
    const PolyZonotope X =
        X0.is<PolyZonotope>() ? X0.as<PolyZonotope>() : PolyZonotope(X0.as<Zonotope>());
    LocationResult out = aux_start(location, X, time);
    // 2. alone after the horizon
    if (problem_->t_final < time[0]) {
        return out;
    }
    // 3. the windows, until a specification is violated or the sets leave the invariant
    const Location &loc = (*locations_)[std::size_t(location)];
    const Stay s = aux_stay(loc, location, *problem_, *alg_);
    const std::vector<Window> windows =
        aux_windows(s, X, time, problem_->t_final - time[0], priv_active_specs(loc, specs), out);
    // 4. the jumps, none after a violation
    if (out.verified) {
        aux_jumps(s, windows, time, problem_->final_locations, alg_->guard_intersect,
                  alg_->check_flow, alg_->guard_split, out);
    }
    // 5. the stay
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
