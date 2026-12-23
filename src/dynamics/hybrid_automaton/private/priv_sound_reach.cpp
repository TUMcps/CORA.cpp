// priv_sound_reach - the hybrid reach that is proven to hold every run
//
// Every branch is a stay in a location from a bundle and an uncertain start time to the horizon or
// out of the invariant, with the jumps through the guards its sets meet. All rounding errors are in
// the sets. It covers automata of LinearSys or of NonlinearSys flows with polytope regions; the
// reason why a problem is not one of them is given as text. The carried errors of a linear flow
// need a Lyapunov weight of its matrix, or of the matrix less its growth where the flow does not
// decay: without one they grow like the norm of the matrix.
//
// Syntax:
//           std::string why = priv_sound_refusal(locations, problem, a);
//           SoundHybridReach run(locations, problem, a);
//           SoundVisit visit = run.visit(location, set, time, specs);
//
// Inputs:
//           locations - the locations of the automaton
//           problem - the problem of reach
//           a - its options
//           location - the index of the location of the stay
//           set - its start bundle
//           time - its uncertain start time
//           specs - the specifications of the location
//
// Outputs:
//           why - why the theorems do not cover the problem, empty if they do
//           visit - the sets, the jumps and whether the specifications hold
//
// See also: priv_reach_queue, priv_sound_flow, priv_sound_crossing

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/HybridVisitFloat.lean
// CORALean: HybridDynamics/Operations/ReachSoundFloat.lean
// CORALean: HybridDynamics/Operations/ExprReachSoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/private/priv_sound_reach.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/standard_method.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_flow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
// What the theorems cover -------------------------------------------------------------------------

/// The entry of a list that holds one value for all locations or one for each.
template <class T>
const T &aux_of(const std::vector<T> &values, std::size_t location) {
    return values[values.size() == 1 ? 0 : location];
}

/// The input set of the location, if the problem has one.
std::optional<Zonotope> aux_input(const HybridReachProblem &problem, std::size_t location) {
    return problem.input_set.empty() ? std::nullopt
                                     : std::optional(aux_of(problem.input_set, location));
}

/// The transition's reset without an input: a matrix B of zeros is none.
bool aux_input_free(const LinearReset &reset) {
    const HostVec B = reset.B() ? reset.B()->data() : HostVec{};
    return std::all_of(B.begin(), B.end(), [](double x) { return x == 0.0; });
}

/// Why a transition from n states is not covered; empty if it is.
std::string aux_refused(const Transition &t, int64_t n) {
    const auto *reset = std::get_if<LinearReset>(&t.reset());
    if (!std::holds_alternative<Polytope>(t.guard())) {
        return "a guard is a level set";
    }
    if (t.is_instant()) {
        return "a transition is instant";
    }
    if (reset == nullptr || !aux_input_free(*reset) || reset->post_state_dim() != n) {
        return "a reset is not x+ = W x + w of the same dimension";
    }
    return "";
}

/// Why the steps of a location are not covered; empty if they are.
std::string aux_refused(const Location &loc, const alg::FlowAlgorithm &flow) {
    if (std::holds_alternative<LinearSys>(loc.flow())) {
        const auto *a = flow.get<alg::Standard>();
        return a != nullptr && a->linear_step != alg::LinearStep::coralean &&
                       a->method != alg::StandardMethod::cora
                   ? ""
                   : "a linear flow does not take the sound steps of alg::Standard";
    }
    const auto *a = flow.get<alg::Linearization>();
    const bool steps = std::holds_alternative<NonlinearSys>(loc.flow()) && a != nullptr &&
                       a->tensor_order == 2 && a->error_bound == alg::ErrorBound::loop &&
                       a->linear_step == alg::LinearStep::closed_form;
    return steps ? ""
                 : "a flow is neither linear nor stepped by alg::Linearization with tensor_order "
                   "2, error_bound loop and linear_step closed_form";
}

/// Why the start set or the options of the guards are not covered; empty if they are.
std::string aux_refused(const HybridReachProblem &problem, const alg::HybridStandard &a) {
    const std::vector<alg::Enclose> &enclose = priv_enclose_of(a.guard_intersect);
    if (!problem.initial_set) {
        return "the initial set is a polynomial zonotope";
    }
    if (std::count(enclose.begin(), enclose.end(), alg::Enclose::flow) > 0) {
        return "enclose has the basis flow";
    }
    return a.time_point_swap && a.check_flow_certified
               ? ""
               : "time_point_swap or check_flow_certified is off";
}

/// Why a location, its transitions or its steps are not covered; empty if they are.
std::string aux_refused(const std::vector<Location> &locations, std::size_t i,
                        const alg::HybridStandard &a) {
    const Location &loc = locations[i];
    if (loc.flow().index() != locations.front().flow().index()) {
        return "the flows are of different classes";
    }
    if (!std::holds_alternative<Polytope>(loc.invariant())) {
        return "an invariant is a level set";
    }
    std::string why = aux_refused(loc, priv_flow_of(loc, int64_t(i), a));
    for (const Transition &t : loc.transitions()) {
        why = why.empty() ? aux_refused(t, loc.dim()) : why;
    }
    return why;
}

/// Whether the automaton asks for the sound steps by the method of a linear flow.
bool aux_asked(const alg::HybridStandard &a) {
    return std::any_of(a.flow.begin(), a.flow.end(), [](const alg::FlowAlgorithm &f) {
        const auto *standard = f.get<alg::Standard>();
        return standard != nullptr && standard->method == alg::StandardMethod::sound;
    });
}

/// Whether a linear flow takes alg::Standard with e^{A dt} where the sound steps are not taken.
bool aux_needs_expm(const std::vector<Location> &locations, const alg::HybridStandard &a) {
    for (std::size_t i = 0; i < locations.size(); ++i) {
        const alg::FlowAlgorithm flow = priv_flow_of(locations[i], int64_t(i), a);
        const auto *standard = flow.get<alg::Standard>();
        if (standard != nullptr && standard->linear_step != alg::LinearStep::coralean &&
            standard->method == alg::StandardMethod::automatic) {
            return true;
        }
    }
    return false;
}

/// Whether all data of the problem is on the lean backend.
bool aux_on_lean(const std::vector<Location> &locations, const HybridReachProblem &problem) {
    if (!problem.initial_set || !problem.initial_set->center().computes_as_lean()) {
        return false;
    }
    return std::all_of(locations.begin(), locations.end(), [](const Location &loc) {
        const auto *sys = std::get_if<LinearSys>(&loc.flow());
        return loc.c().computes_as_lean() && (sys == nullptr || sys->A().computes_as_lean());
    });
}


// A location on the host --------------------------------------------------------------------------

/// The input set in the state space, B U + c (Location.inputSetFloat).
FloatZono aux_state_input(const Location &loc, const std::optional<Zonotope> &U) {
    const FloatZono c = priv_float_point(loc.c().data());
    if (!U || !loc.B()) {
        return c;
    }
    return priv_float_plus(priv_float_map(loc.B()->data(), priv_float_from(*U)), c);
}

/// The location with its transitions, those into a final location not followed.
SoundLocation aux_host(const Location &loc, const std::vector<int64_t> &final_locations,
                       const std::optional<Zonotope> &U, double dt) {
    SoundLocation out;
    out.n = loc.dim();
    out.time_step = dt;
    out.invariant = priv_float_rows(std::get<Polytope>(loc.invariant()));
    if (const auto *sys = std::get_if<LinearSys>(&loc.flow())) {
        out.A = sys->A().data();
        out.V = aux_state_input(loc, U);
    }
    for (const Transition &t : loc.transitions()) {
        const auto &reset = std::get<LinearReset>(t.reset());
        out.transitions.push_back(
            {priv_float_rows(std::get<Polytope>(t.guard())), reset.A().data(),
             reset.c() ? reset.c()->data() : HostVec(std::size_t(out.n), 0.0), t.target(),
             std::count(final_locations.begin(), final_locations.end(), t.target()) == 0});
    }
    return out;
}


// The sets of a stay ------------------------------------------------------------------------------

/// Raises if the bundle has an entry that is not finite: a bound that overflowed.
void aux_check_finite(const FloatBundle &B) {
    if (!priv_float_finite(B)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "a set of the location is not finite: the bound of its rounding errors "
                  "overflowed; shorten the horizon or the time step");
    }
}

/// The set that the specification is checked on in the last window: the set at a time point if the
/// specification is for this instant alone, else the set over the step.
const Set &aux_checked_set(const ReachSet<Set> &R, const Specification &spec) {
    const std::optional<TimeSpan> &window = spec.time();
    const std::size_t k = R.time_interval.size() - 1;
    if (window && window->first == window->second) {
        for (const std::size_t j : {k, k + 1}) {
            const TimeRange &t = R.time_point_times[j];
            if (t[0] == window->first && t[1] == window->first) {
                return R.time_point[j];
            }
        }
    }
    return R.time_interval[k];
}

/// Raises for a problem that is not covered, by the reason `why` (empty: it is), if the proven
/// steps were asked for or the lean backend has no other ones.
void aux_refuse(const std::string &why, bool asked, bool needs_expm) {
    if (!why.empty() && asked) {
        CORA_FAIL(Error::not_supported,
                  "method = sound of alg::Standard in a hybrid automaton: " + why);
    }
    if (!why.empty() && needs_expm) {
        CORA_FAIL(Error::not_supported,
                  "the lean backend has the proven steps only for this hybrid automaton: " + why +
                      "; take linear_step = coralean of alg::Standard or another backend");
    }
}


// The run -----------------------------------------------------------------------------------------

/// The curvature of all locations: by an option, else from the speed if one has a constant input.
alg::Curvature aux_curvature(const std::vector<Location> &locations,
                             const HybridReachProblem &problem, const alg::HybridStandard &a) {
    bool constant_input = false;
    for (std::size_t i = 0; i < locations.size(); ++i) {
        const alg::FlowAlgorithm flow = priv_flow_of(locations[i], int64_t(i), a);
        const auto *standard = flow.get<alg::Standard>();
        if (standard == nullptr) {
            continue;
        }
        if (standard->curvature != alg::Curvature::automatic) {
            return standard->curvature;
        }
        const HostVec v = aux_state_input(locations[i], aux_input(problem, i)).c;
        constant_input =
            constant_input || std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; });
    }
    return constant_input ? alg::Curvature::speed : alg::Curvature::matrix;
}

/// The stay in a location, the times t of which are those of the run from `time` on: the sets for
/// the user are added to the result, the windows are returned.
std::vector<FloatWindow> aux_windows(SoundFlow &flow, const SoundLocation &loc,
                                     const FloatBundle &X0, const TimeRange &time, double t_final,
                                     const Tensor &like, const std::vector<Specification> &specs,
                                     LocationResult &out) {
    std::vector<FloatWindow> windows;
    ReachSet<Set> &R = out.R;
    const auto add = [&](FloatWindow w) {
        aux_check_finite(w.set);
        aux_check_finite(w.stop);
        // the sets with the times of the run, both ends of the start time
        const double end = time[0] + w.stop_time, late = time[1] + w.stop_time;
        R.time_interval.push_back(priv_float_set(w.set, like));
        R.time_interval_times.push_back({time[0] + w.start_time, late});
        R.time_point.push_back(priv_float_set(w.stop, like));
        R.time_point_times.push_back({end, late});
        windows.push_back(std::move(w));
        // on while the specifications hold and the set may be in the invariant
        out.verified = priv_sound_specs_hold(specs, R);
        return out.verified && !priv_float_misses(windows.back().set, loc.invariant);
    };
    priv_sound_stay(flow, X0, loc.time_step, t_final - time[0], add);
    return windows;
}

/// The jumps at the times of the run, their sets for the user and on the host.
void aux_add_jumps(std::vector<SoundJump> jumps, const TimeRange &time, const Tensor &like,
                   SoundVisit &out) {
    for (SoundJump &jump : jumps) {
        aux_check_finite(jump.set);
        out.result.jumps.push_back({priv_float_set(jump.set, like),
                                    jump.target,
                                    {time[0] + jump.start_time, time[1] + jump.stop_time}});
        out.sets.push_back(std::move(jump.set));
    }
}

/// The result with the start set at its times alone.
LocationResult aux_start(int64_t location, const FloatBundle &X0, const TimeRange &time,
                         const Tensor &like) {
    aux_check_finite(X0);
    LocationResult out;
    out.R.location = location;
    out.R.time_point.push_back(priv_float_set(X0, like));
    out.R.time_point_times.push_back(time);
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The specifications ------------------------------------------------------------------------------

bool priv_sound_specs_hold(const std::vector<Specification> &specs, const ReachSet<Set> &R) {
    const TimeRange &t = R.time_interval_times.back();
    return std::all_of(specs.begin(), specs.end(), [&](const Specification &spec) {
        return spec.check(aux_checked_set(R, spec), TimeSpan{t[0], t[1]});
    });
}


// What the theorems cover -------------------------------------------------------------------------

std::string priv_sound_refusal(const std::vector<Location> &locations,
                               const HybridReachProblem &problem, const alg::HybridStandard &a) {
    // 1. the start set and the options of the guards
    std::string why = aux_refused(problem, a);
    // 2. every location: its class, its regions and its steps
    for (std::size_t i = 0; i < locations.size() && why.empty(); ++i) {
        why = aux_refused(locations, i, a);
    }
    // 3. the first reason, if any
    return why;
}

bool priv_takes_sound(const std::vector<Location> &locations, const HybridReachProblem &problem,
                      const alg::HybridStandard &a) {
    // 1. asked for by an option, or the default of the lean backend
    const bool asked = aux_asked(a);
    // 2. else not taken
    if (!asked && !aux_on_lean(locations, problem)) {
        return false;
    }
    // 3. what is not covered is refused where nothing else can run
    const std::string why = priv_sound_refusal(locations, problem, a);
    aux_refuse(why, asked, aux_needs_expm(locations, a));
    // 4. the other steps for the rest
    return why.empty();
}


// The visits --------------------------------------------------------------------------------------

SoundHybridReach::SoundHybridReach(const std::vector<Location> &locations,
                                   const HybridReachProblem &problem, const alg::HybridStandard &a)
    : locations_(&locations), problem_(&problem), alg_(&a),
      curvature_(aux_curvature(locations, problem, a)), stays_(locations.size()) {}

FloatBundle SoundHybridReach::initial_set() const {
    // 1. the zonotope, without an error
    return {priv_float_from(*problem_->initial_set)};
}

SoundHybridReach::Stay &SoundHybridReach::stay(int64_t location) {
    // 1. the stay of the location
    Stay &out = stays_[std::size_t(location)];
    // 2. built at the first visit
    if (!out.flow) {
        out = build(std::size_t(location));
    }
    // 3. the stay
    return out;
}

SoundHybridReach::Stay SoundHybridReach::build(std::size_t i) const {
    // 1. the location on the host
    const Location &loc = (*locations_)[i];
    const std::optional<Zonotope> U = aux_input(*problem_, i);
    const alg::FlowAlgorithm flow = priv_flow_of(loc, int64_t(i), *alg_);
    // 2. its transitions, those into a final location not followed
    Stay out{aux_host(loc, problem_->final_locations, U, aux_of(alg_->time_step, i)), nullptr};
    // 3. the steps of a linear flow, with a weight for the growth over the horizon
    if (const auto *sys = std::get_if<LinearSys>(&loc.flow())) {
        out.flow = priv_sound_linear_flow(sys->A(), out.location.V,
                                          flow.get<alg::Standard>()->zonotope_order, curvature_,
                                          problem_->t_final - problem_->t_start);
        return out;
    }
    // 4. the steps of a nonlinear flow
    out.flow =
        priv_sound_nonlinear_flow(std::get<NonlinearSys>(loc.flow()), U,
                                  *flow.get<alg::Linearization>(), problem_->initial_set->center());
    return out;
}

SoundVisit SoundHybridReach::visit(int64_t location, const FloatBundle &X0, const TimeRange &time,
                                   const std::vector<Specification> &specs) {
    // 1. the start set at its times
    const Tensor &like = problem_->initial_set->center();
    SoundVisit out{aux_start(location, X0, time, like), {}};
    // 2. alone after the horizon
    if (problem_->t_final < time[0]) {
        return out;
    }
    // 3. the windows, until a specification is violated or the sets leave the invariant
    Stay &s = stay(location);
    const std::vector<FloatWindow> windows =
        aux_windows(*s.flow, s.location, X0, time, problem_->t_final, like,
                    priv_active_specs((*locations_)[std::size_t(location)], specs), out.result);
    // 4. the jumps, none after a violation
    if (out.result.verified) {
        aux_add_jumps(
            priv_sound_jumps(s.location, X0, windows, alg_->guard_intersect, alg_->check_flow),
            time, like, out);
    }
    // 5. the stay
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
