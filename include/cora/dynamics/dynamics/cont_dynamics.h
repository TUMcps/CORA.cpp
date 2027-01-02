// cont_dynamics - what the dynamic systems share: the problems they are asked and the reachable set
//
// A problem holds what an operation is asked (the initial set, the inputs, the time horizon); how
// it is solved is a separate algorithm struct (see algorithms.h). Both are plain structs with
// defaults and a field list, so C++ fills them with designated initializers and Python with keyword
// arguments. The reachable sets of every system are a ReachSet.
//
// Syntax:
//           ReachSet<> R = sys.reach({.initial_set = X0, .t_final = 2.0},
//                                    alg::Standard{.time_step = 0.1});
//           auto x = sys.simulate({.initial_state = x0, .t_final = 2.0},
//                                 alg::Exact{.time_step = 0.1});
//
// See also: dynamics/algorithms.h, dynamics/linear_sys/linear_sys.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@contDynamics/contDynamics.m
// CORA: global/classes/@reachSet/reachSet.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::dynamics {
// The results -------------------------------------------------------------------------------------

/// The time [lower, upper] of a set; a jump of a hybrid automaton makes the times uncertain.
using TimeRange = std::array<double, 2>;

namespace detail {

/// The record of a reachable set from the records of its sets and its times (ReachSet::record).
Record reach_set_record(const std::vector<Record> &time_interval,
                        const std::vector<Record> &time_point, double time_step,
                        const std::vector<double> &time,
                        const std::vector<TimeRange> &time_interval_times,
                        const std::string &algorithm, double computing_time);

} // namespace detail

/// The reachable sets of every system in the set class S: time_interval[k] over
/// [k*time_step, (k+1)*time_step] (empty in discrete time), time_point[k] at k*time_step. The
/// fields below `time` are for the systems that have more to say; the others leave them empty.
template <class S = sets::Zonotope>
struct ReachSet {
    /// The sets over the steps (empty in discrete time).
    std::vector<S> time_interval = {};
    /// The sets at the step times.
    std::vector<S> time_point = {};
    /// The step size; 0 for an adaptive step size.
    double time_step = 0;
    /// The step times t_0 = 0, ..., t_K of an adaptive step size; else empty.
    std::vector<double> time = {};
    /// The linearization errors added to the sets (discrete-time nonlinear systems): error[k] is
    /// that of time_point[k], the first being 0.
    std::vector<sets::Zonotope> error = {};
    /// The algebraic variables over each step (differential-algebraic systems), as time_interval.
    std::vector<sets::Zonotope> algebraic = {};
    /// The outer approximation beside an inner one (inner_scaling, inner_projection and
    /// inner_parallelotope): the sets at the step times of time_point; else empty.
    std::vector<sets::Zonotope> outer_time_point = {};
    /// The outer approximation over each step, where the inner algorithm computes one.
    std::vector<sets::Zonotope> outer_time_interval = {};
    /// Whether the steps are proven to hold every state, up to the run's rounding to nearest (about
    /// 1e-12 of the set); false without a proof, or for data that the proven steps cannot read.
    bool proven = false;
    /// Whether the run reached the horizon (a run of a network's closed loop may stop early).
    bool completed = true;
    /// Whether a set over a step violated the specification and stopped the run.
    bool violated = false;
    /// Whether the sets grew without bound and stopped the run.
    bool exploded = false;
    /// The location of a hybrid automaton that this visit is in (0-based).
    int64_t location = 0;
    /// The branch whose jump started this visit (-1 for the first).
    int64_t parent = -1;
    /// The times of the time_point sets, which a jump makes uncertain.
    std::vector<TimeRange> time_point_times = {};
    /// The times of the time_interval sets, which a jump makes uncertain.
    std::vector<TimeRange> time_interval_times = {};
    /// The name of the algorithm that computed the sets; "" if none was recorded.
    std::string algorithm = "";
    /// The time the algorithm took, in seconds; 0 if none was recorded.
    double computing_time = 0;
    /// The own reduction that the sets rest on (ReductionScope), which nothing checks; else "".
    std::string trusted = "";

    /// The fields of the reachable set: the algorithm, the steps, the time span, the class of the
    /// sets and the computing time; the sets themselves in JSON (display.h).
    Record record() const {
        return detail::reach_set_record(records(time_interval), records(time_point), time_step,
                                        time, time_interval_times, algorithm, computing_time);
    }

  private:
    /// The records of sets.
    static std::vector<Record> records(const std::vector<S> &sets) {
        std::vector<Record> out;
        out.reserve(sets.size());
        for (const S &set : sets) {
            // a probabilistic zonotope is no ContSet, and has a record of its own
            if constexpr (std::is_convertible_v<const S &, const sets::ContSet &>) {
                out.push_back(static_cast<const sets::ContSet &>(set).record());
            } else {
                out.push_back(set.record());
            }
        }
        return out;
    }
};

/// Prints the block of the reachable set (its JSON object with OutputFormat::json).
template <class S>
std::ostream &operator<<(std::ostream &out, const ReachSet<S> &R) {
    write_display(out, R.record());
    return out;
}

/// The Jacobians of f or g at a point, keyed by the variable: x (rows, n), u (rows, m), y (rows,
/// p; undefined without algebraic variables). Without algebraic variables the
/// blocks are (f.x, f.u), with them (f.x, f.u, f.y, g.x, g.u, g.y).
struct Jacobians {
    /// The Jacobian with respect to the states x.
    Tensor x;
    /// The Jacobian with respect to the inputs u.
    Tensor u;
    /// The Jacobian with respect to the algebraic variables y; undefined without them.
    Tensor y;
};

/// The second derivatives of one function over a box z = (x, [y,] u): each component row-major
/// (i, j, k) over the variables; an entry that is identically 0 is empty.
using Hessians = std::vector<std::optional<tensor::Range>>;


// The problems ------------------------------------------------------------------------------------

/// What reach and verify are asked of every system: the initial set, the inputs
/// and the time horizon; a field is there when a system needs it, and a system rejects the
/// fields it does not use (see reject_unused).
template <class S = sets::Zonotope>
struct ReachProblem {
    std::optional<S> initial_set = std::nullopt; ///< the initial set X0, required
    /// The set U of the input u(t); none: no input.
    std::optional<sets::Zonotope> input_set = std::nullopt;
    double t_final = 0; ///< the time horizon, positive
    /// The set W added to the states of a discrete-time system, and the set V added to
    /// its outputs.
    std::optional<sets::Zonotope> disturbance_set = std::nullopt, noise_set = std::nullopt;
    /// The nominal input: (m) constant, or one row per step (K, m) (the u_trans of
    /// a differential-algebraic system). The set U is around it.
    std::optional<Tensor> input = std::nullopt;
    std::optional<Tensor> y0_guess = std::nullopt; ///< the guess of the algebraic variables (p)
    double t_start = 0; ///< the start time of a differential-algebraic system
    /// The set of the parameters p of a parametric system: an interval (q), or one per step (K, q).
    std::optional<sets::Interval> parameter_set = std::nullopt;

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("initial_set", &ReachProblem::initial_set),
            field("input_set", &ReachProblem::input_set), field("t_final", &ReachProblem::t_final),
            field("disturbance_set", &ReachProblem::disturbance_set),
            field("noise_set", &ReachProblem::noise_set), field("input", &ReachProblem::input),
            field("y0_guess", &ReachProblem::y0_guess), field("t_start", &ReachProblem::t_start),
            field("parameter_set", &ReachProblem::parameter_set));
    }

    /// The same problem with the initial set held as a Set of any class, as simulate_random takes
    /// it; one problem serves reach and simulate_random.
    template <class T>
        requires(std::is_same_v<T, sets::Set> && !std::is_same_v<S, T>)
    operator ReachProblem<T>() const { // NOLINT(google-explicit-constructor): the same problem
        return ReachProblem<T>{.initial_set =
                                   initial_set ? std::optional<T>(T(*initial_set)) : std::nullopt,
                               .input_set = input_set,
                               .t_final = t_final,
                               .disturbance_set = disturbance_set,
                               .noise_set = noise_set,
                               .input = input,
                               .y0_guess = y0_guess,
                               .t_start = t_start,
                               .parameter_set = parameter_set};
    }
};


// The fields a system uses ------------------------------------------------------------------------

/// The fields of a ReachProblem a system uses, besides initial_set, input_set and t_final.
enum class Uses : unsigned {
    /// No field besides the three always used.
    nothing = 0,
    /// The set W added to the states.
    disturbance_set = 1,
    /// The set V added to the outputs.
    noise_set = 2,
    /// The nominal input.
    input = 4,
    /// The guess of the algebraic variables.
    y0_guess = 8,
    /// The start time.
    t_start = 16,
    /// The set of the parameters.
    parameter_set = 32
};

/// The union of two sets of used fields.
constexpr Uses operator|(Uses a, Uses b) {
    return static_cast<Uses>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}

/// Fails if the problem sets a field that the system of `op` does not use (an input of its own
/// would otherwise be ignored without a word); called where the entry point checks.
template <class S>
void reject_unused(const ReachProblem<S> &p, Uses uses) {
    const auto reject = [&](bool set, Uses u, const char *name) {
        if (set && (static_cast<unsigned>(uses) & static_cast<unsigned>(u)) == 0) {
            CORA_FAIL(Error::not_supported,
                      std::string("the system does not use the field ") + name);
        }
    };
    reject(p.disturbance_set.has_value(), Uses::disturbance_set, "disturbance_set");
    reject(p.noise_set.has_value(), Uses::noise_set, "noise_set");
    reject(p.input.has_value(), Uses::input, "input");
    reject(p.y0_guess.has_value(), Uses::y0_guess, "y0_guess");
    reject(p.t_start != 0, Uses::t_start, "t_start");
    reject(p.parameter_set.has_value(), Uses::parameter_set, "parameter_set");
}

/// What simulate is asked.
struct SimulationProblem {
    Tensor initial_state; ///< the start points as rows (..., N, n), required
    /// The input, if the problem has one.
    std::optional<Tensor> input = std::nullopt;
    double t_final = 0; ///< the time horizon, positive
    /// The input of each step: input_signal[k] (N, m) or (m) at step k; a
    /// discrete-time system takes it instead of `input`.
    std::optional<std::vector<Tensor>> input_signal = std::nullopt;
    bool with_output = false; ///< also the outputs y of a system that has them
    /// The disturbance w of a linear system with E, constant: one vector (r) or a row per run.
    std::optional<Tensor> disturbance = std::nullopt;
    /// The noise v of a linear system with F on its outputs, constant: (s) or a row per run.
    std::optional<Tensor> noise = std::nullopt;
    /// The parameters p of a parametric system, constant: one vector (q) or a row per run (N, q).
    std::optional<Tensor> parameter = std::nullopt;

    /// The fields Python fills by keyword; the signal is given through the simulate of each system.
    static constexpr auto fields() {
        return std::make_tuple(field("initial_state", &SimulationProblem::initial_state),
                               field("input", &SimulationProblem::input),
                               field("t_final", &SimulationProblem::t_final),
                               field("with_output", &SimulationProblem::with_output),
                               field("disturbance", &SimulationProblem::disturbance),
                               field("noise", &SimulationProblem::noise),
                               field("parameter", &SimulationProblem::parameter));
    }
};

/// Fails if the problem sets a parameter, which only a parametric system has.
inline void reject_parameter(const SimulationProblem &p) {
    if (p.parameter) {
        CORA_FAIL(Error::not_supported, std::string("the system does not use the field parameter"));
    }
}

/// Fails if the problem sets a disturbance or a noise, which only a linear system has, or a
/// parameter.
inline void reject_unused(const SimulationProblem &p) {
    if (p.disturbance || p.noise) {
        CORA_FAIL(Error::not_supported, std::string("the system does not use the field ") +
                                            (p.disturbance ? "disturbance" : "noise"));
    }
    reject_parameter(p);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
