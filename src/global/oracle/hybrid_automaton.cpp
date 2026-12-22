// hybrid_automaton - lean::HybridAutomaton, the reach loop of a hybrid automaton by CORALean
//
// Sends `hybridAutomaton.reach` with the locations as a list of objects (the flow's fields at the
// top level of each, as the linear-system ops, then invariant, timeStep and transitions) and
// reads the branches (README, "hybridAutomaton.").
//
// Syntax:
//           auto branches = lean::HybridAutomaton::reach(locations, 0, R0, 0, t_final, 10, 50);
//
// Inputs:
//           locations - the flow, invariant, transitions and time step of every location
//           start_loc - the index of the location of R0
//           R0 - the initial set, a zonotope
//           t_start - the start time
//           t_final - the final time
//           taylor_terms - the number of Taylor terms of the steps
//           zonotope_order - the order the sets are reduced to
//
// Outputs:
//           branches - one branch per stay: its location, the branch that produced it and its
//             time-interval sets
//
// See also: request.h

// Authors:       Claude Sonnet 5.5
// Written:       12-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the wrapper of the oracle, CORA has no such class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/hybrid_automaton.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/standard_method.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A location as the oracle reads it; its dtype is that of its first lean member.
Wire aux_location(const HybridLocation &loc) {
    Json json = Json::object();
    std::string dtype;
    const auto put = [&](const char *key, const Wire &w) {
        json.set(key, w.json);
        if (dtype.empty()) {
            dtype = w.dtype;
        }
    };
    put("A", Tensor::from(loc.flow.A));
    if (loc.flow.B) {
        put("B", Tensor::from(*loc.flow.B));
    }
    if (loc.flow.c) {
        put("c", Tensor::from(*loc.flow.c));
    }
    if (loc.flow.U) {
        put("U", Zonotope(*loc.flow.U));
    }
    put("invariant", Polytope(loc.invariant));
    put("timeStep", Wire(loc.time_step));
    // the transitions: guard, reset x -> W x + w and target
    Json transitions = Json::array();
    for (const HybridTransition &t : loc.transitions) {
        Json tr = Json::object();
        tr.set("guard", Wire(Polytope(t.guard)).json)
            .set("W", Wire(Tensor::from(t.W)).json)
            .set("w", Wire(Tensor::from(t.w)).json)
            .set("target", Json(t.target));
        transitions.push(std::move(tr));
    }
    json.set("transitions", std::move(transitions));
    return {std::move(json), dtype};
}

/// Fails with not_supported unless `ok`.
void aux_require(bool ok, const char *message) {
    if (!ok) {
        CORA_FAIL(Error::not_supported, message);
    }
}

/// The options of the one flow of all locations: an alg::Standard, the step of the oracle.
cora::dynamics::alg::Standard aux_standard_flow(const cora::dynamics::alg::FlowAlgorithm &flow,
                                                std::size_t count) {
    const auto *standard = flow.get<cora::dynamics::alg::Standard>();
    aux_require(standard != nullptr && count == 1, "lean reach: one alg::Standard for every flow");
    aux_require(standard->method != cora::dynamics::alg::StandardMethod::sound,
                "lean reach: the locations have no sound steps; leave method at its default");
    return *standard;
}

/// The time m*2^e of the oracle, rounded to the nearest double: a time k dt of a step size that is
/// not a power of two is exact there and has more than 53 bits.
double aux_time(const std::string &text) {
    const std::size_t star = text.find("*2^");
    if (star == std::string::npos) {
        CORA_FAIL(Error::wrong_value, "expected a time m*2^e, got '" + text + "'");
    }
    return static_cast<double>(
        std::ldexp(std::stold(text.substr(0, star)), std::stoi(text.substr(star + 3))));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The locations -----------------------------------------------------------------------------------

std::vector<HybridBranch> HybridAutomaton::reach(const std::vector<HybridLocation> &locations,
                                                 int64_t start_loc, const cora::sets::Zonotope &R0,
                                                 double t_start, double t_final,
                                                 int64_t taylor_terms, int64_t zonotope_order,
                                                 std::optional<int64_t> final_loc, bool check_flow,
                                                 const std::vector<std::string> &names) {
    // the locations travel as a list of objects
    Json list = Json::array();
    std::string dtype;
    for (const HybridLocation &loc : locations) {
        const Wire w = aux_location(loc);
        if (dtype.empty()) {
            dtype = w.dtype;
        }
        list.push(w.json);
    }
    // the names to enclose, as a list
    Json enclose = Json::array();
    for (const std::string &name : names) {
        enclose.push(Json(name));
    }
    std::vector<Operand> operands = {{"locations", Wire(std::move(list), dtype)},
                                     {"startLoc", start_loc},
                                     {"R0", Zonotope(R0)},
                                     {"tStart", t_start},
                                     {"tFinal", t_final},
                                     {"taylorTerms", taylor_terms},
                                     {"zonotopeOrder", zonotope_order},
                                     {"guardIntersect", "zonoGirard"},
                                     {"enclose", Wire(std::move(enclose), "")}};
    if (final_loc) {
        operands.push_back({"finalLoc", *final_loc});
    }
    if (check_flow) {
        operands.push_back({"checkFlow", true});
    }
    // one object per branch
    std::vector<HybridBranch> branches;
    for (const Reply &b : ask("hybridAutomaton.reach", operands).list("branches")) {
        std::vector<cora::sets::Zonotope> sets;
        for (const Zonotope &Z : b.get<std::vector<Zonotope>>("timeInterval")) {
            sets.push_back(Z.gather().first);
        }
        const std::vector<std::string> t = b.get<std::vector<std::string>>("tStart");
        branches.push_back({b.get<int64_t>("loc"),
                            b.get<std::optional<int64_t>>("parent"),
                            std::move(sets),
                            {aux_time(t.at(0)), aux_time(t.at(1))}});
    }
    return branches;
}


// The automaton -----------------------------------------------------------------------------------

std::vector<HybridBranch> HybridAutomaton::reach(const cora::dynamics::HybridAutomaton &HA,
                                                 const cora::dynamics::HybridReachProblem &problem,
                                                 const cora::dynamics::alg::HybridStandard &alg) {
    // the problem must be one the op serves
    const auto &given = HA.locations();
    aux_require(problem.initial_set && problem.final_locations.size() <= 1 &&
                    (problem.input_set.empty() || problem.input_set.size() == 1 ||
                     problem.input_set.size() == given.size()),
                "lean reach: a zonotope start set, at most one final location and one input "
                "set per location are served");
    // the locations with the input set and the step size of each
    std::vector<HybridLocation> locations;
    for (std::size_t i = 0; i < given.size(); ++i) {
        const cora::dynamics::Location &loc = given[i];
        const auto *flow = std::get_if<cora::dynamics::LinearSys>(&loc.flow());
        const auto *invariant = std::get_if<cora::sets::Polytope>(&loc.invariant());
        aux_require(flow && invariant, "lean reach: linear flows and polytope invariants");
        // c and w go to the oracle as CORA's columns
        HybridLocation out{
            {flow->A(), loc.B(), loc.c().expand_dims(-1), std::nullopt}, *invariant, {}, 0};
        if (!problem.input_set.empty()) {
            out.flow.U = problem.input_set[problem.input_set.size() == 1 ? 0 : i];
        }
        out.time_step = alg.time_step[alg.time_step.size() == 1 ? 0 : i];
        // its transitions
        for (const cora::dynamics::Transition &t : loc.transitions()) {
            const auto *guard = std::get_if<cora::sets::Polytope>(&t.guard());
            const auto *reset = std::get_if<cora::dynamics::LinearReset>(&t.reset());
            aux_require(guard && reset && !reset->B() && !t.is_instant(),
                        "lean reach: polytope guards, resets x -> W x + w");
            const cora::Tensor w =
                (reset->c() ? *reset->c() : loc.c().zeros_like()).expand_dims(-1);
            out.transitions.push_back({*guard, reset->A(), w, t.target()});
        }
        locations.push_back(std::move(out));
    }
    // the bases of zonoGirard, one name each
    const auto *girard = std::get_if<cora::dynamics::alg::ZonoGirard>(&alg.guard_intersect);
    aux_require(girard && girard->enclose.size() == 1 &&
                    girard->enclose[0] != cora::dynamics::alg::Enclose::flow,
                "lean reach: zonoGirard with the one basis box or pca");
    const std::vector<std::string> names{
        girard->enclose[0] == cora::dynamics::alg::Enclose::box ? "box" : "pca"};
    // one alg::Standard for every flow (none: its defaults)
    const cora::dynamics::alg::Standard standard =
        alg.flow.empty() ? cora::dynamics::alg::Standard{}
                         : aux_standard_flow(alg.flow.front(), alg.flow.size());
    // the final location and the call
    std::optional<int64_t> final_loc;
    if (!problem.final_locations.empty()) {
        final_loc = problem.final_locations.front();
    }
    return reach(locations, problem.start_location, *problem.initial_set, problem.t_start,
                 problem.t_final, standard.taylor_terms, standard.zonotope_order, final_loc,
                 alg.check_flow, names);
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
