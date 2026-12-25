// hybrid_automaton - lean::HybridAutomaton, the reach loop of a hybrid automaton by CORALean
//
// Sends `hybridAutomaton.reach` with the locations as a list of objects (the flow's fields at the
// top level of each, as the linear-system ops, then invariant, timeStep and transitions) and
// reads the branches (README, "hybridAutomaton."). The proven reach is `reachSound` for linear and
// `reachSoundNonlinear` for nonlinear flows, the start set and the answer are bundles.
//
// Syntax:
//           auto branches = lean::HybridAutomaton::reach(locations, 0, R0, 0, t_final, 10, 50);
//           auto sound = lean::HybridAutomaton::reach_sound(HA, problem, alg, weights, speed);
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the wrapper of the oracle, CORA has no such class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/hybrid_automaton.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/horizon_step.h"
#include "specification/private/priv_polytope_of.h"

#include <algorithm>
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

/// The transitions as a list of objects.
Json aux_transitions(const HybridLocation &loc) {
    Json transitions = Json::array();
    for (const HybridTransition &t : loc.transitions) {
        Json tr = Json::object();
        tr.set("guard", Wire(Polytope(t.guard)).json)
            .set("W", Wire(Tensor::from(t.W)).json)
            .set("w", Wire(Tensor::from(t.w)).json)
            .set("target", Json(t.target));
        transitions.push(std::move(tr));
    }
    return transitions;
}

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
    json.set("transitions", aux_transitions(loc));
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
    return *standard;
}

/// The locations of the automaton with the input set and the step size of each; the regions are
/// polytopes and the resets have no input. A nonlinear flow has no matrices here.
std::vector<HybridLocation> aux_locations(const cora::dynamics::HybridAutomaton &HA,
                                          const cora::dynamics::HybridReachProblem &problem,
                                          const cora::dynamics::alg::HybridStandard &alg) {
    const auto &given = HA.locations();
    aux_require(problem.initial_set && problem.final_locations.size() <= 1 &&
                    (problem.input_set.empty() || problem.input_set.size() == 1 ||
                     problem.input_set.size() == given.size()),
                "lean reach: a zonotope start set, at most one final location and one input "
                "set per location are served");
    std::vector<HybridLocation> locations;
    for (std::size_t i = 0; i < given.size(); ++i) {
        const cora::dynamics::Location &loc = given[i];
        const auto *flow = std::get_if<cora::dynamics::LinearSys>(&loc.flow());
        const auto *invariant = std::get_if<cora::sets::Polytope>(&loc.invariant());
        aux_require(invariant != nullptr, "lean reach: polytope invariants");
        // c and w go to the oracle as CORA's columns
        HybridLocation out{{flow != nullptr ? flow->A() : loc.c().zeros_like({0, 0}), loc.B(),
                            loc.c().expand_dims(-1), std::nullopt},
                           *invariant,
                           {},
                           0};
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
    return locations;
}


// The proven reach --------------------------------------------------------------------------------

/// The guard intersection and its bases as the fields of the proven reach.
void aux_guard_fields(const cora::dynamics::alg::GuardIntersect &method,
                      std::vector<Operand> &fields) {
    namespace alg = cora::dynamics::alg;
    const auto boxed = [&](alg::CutBox box, int passes) {
        fields.push_back({"box", box == alg::CutBox::fm     ? "fm"
                                 : box == alg::CutBox::cert ? "cert"
                                                            : "both"});
        fields.push_back({"fmPasses", passes});
    };
    const char *name = "zonoGirard";
    if (const auto *nondet = std::get_if<alg::NondetGuard>(&method)) {
        name = "nondetGuard";
        boxed(nondet->box, nondet->fm_passes);
    } else if (const auto *cut = std::get_if<alg::ConZonotopeGuard>(&method)) {
        name = "conZonotope";
        fields.push_back({"guardOrder", cut->guard_order});
        boxed(cut->box, cut->fm_passes);
    }
    fields.push_back({"guardIntersect", name});
    // the bases, one name each
    Json enclose = Json::array();
    std::visit(
        [&](const auto &m) {
            for (const alg::Enclose e : m.enclose) {
                aux_require(e != alg::Enclose::flow, "lean reach: the bases box and pca");
                enclose.push(Json(e == alg::Enclose::box ? "box" : "pca"));
            }
        },
        method);
    fields.push_back({"enclose", Wire(std::move(enclose), "")});
}

/// The location of a nonlinear flow: its trees, its input set, the regions and the step size.
Wire aux_expr_location(const cora::dynamics::NonlinearSys &sys, const HybridLocation &loc) {
    Json json = Json::object(), f = Json::array();
    for (const cora::tensor::Expr &e : sys.expressions()) {
        f.push(Json::parse(e.to_json(int(sys.dim()), [](double x) { return Tensor::encode(x); })));
    }
    const Wire invariant = Polytope(loc.invariant);
    json.set("f", std::move(f)).set("m", Json(sys.input_dim()));
    // the input set of the location, then its transitions
    if (loc.flow.U) {
        json.set("U", Wire(Zonotope(*loc.flow.U)).json);
    }
    json.set("invariant", invariant.json)
        .set("timeStep", Wire(loc.time_step).json)
        .set("transitions", aux_transitions(loc));
    return {std::move(json), invariant.dtype};
}

/// A guard or an invariant: a polytope, or the constraints of a level set.
Json aux_region(const cora::dynamics::Region &region, int64_t n, std::string &dtype) {
    if (const auto *P = std::get_if<cora::sets::Polytope>(&region)) {
        const Wire w = Polytope(*P);
        dtype = w.dtype;
        return w.json;
    }
    const auto &G = std::get<cora::sets::LevelSet>(region);
    Json constraints = Json::array();
    for (std::size_t i = 0; i < G.equations().size(); ++i) {
        Json c = Json::object();
        c.set("f", Json::parse(G.equations()[i].to_json(
                       int(n), [](double x) { return Tensor::encode(x); })))
            .set("op", Json(G.comp_ops()[i] == cora::sets::CompOp::eq ? "eq" : "le"));
        constraints.push(std::move(c));
    }
    Json out = Json::object();
    out.set("constraints", std::move(constraints));
    return out;
}


// A location of the reach over polynomial zonotopes -----------------------------------------------

/// A location of the reach over polynomial zonotopes.
Json aux_region_location(const cora::dynamics::Location &loc,
                         const cora::dynamics::HybridReachProblem &problem, std::size_t i,
                         double time_step, std::string &dtype) {
    const auto &sys = std::get<cora::dynamics::NonlinearSys>(loc.flow());
    Json json = Json::object(), f = Json::array(), transitions = Json::array();
    for (const cora::tensor::Expr &e : sys.expressions()) {
        f.push(Json::parse(e.to_json(int(sys.dim()), [](double x) { return Tensor::encode(x); })));
    }
    json.set("f", std::move(f)).set("m", Json(sys.input_dim()));
    // the input set of the location, then its transitions
    if (!problem.input_set.empty()) {
        json.set("U",
                 Wire(Zonotope(problem.input_set[problem.input_set.size() == 1 ? 0 : i])).json);
    }
    for (const cora::dynamics::Transition &t : loc.transitions()) {
        const auto *reset = std::get_if<cora::dynamics::LinearReset>(&t.reset());
        aux_require(reset && !reset->B() && !t.is_instant(), "lean reach: resets x -> W x + w");
        const cora::Tensor w = reset->c() ? *reset->c() : reset->A().zeros_like({sys.dim()});
        Json tr = Json::object();
        tr.set("guard", aux_region(t.guard(), sys.dim(), dtype))
            .set("W", Wire(Tensor::from(reset->A())).json)
            .set("w", Wire(Tensor::from(w.expand_dims(-1))).json)
            .set("target", Json(t.target()));
        transitions.push(std::move(tr));
    }
    json.set("invariant", aux_region(loc.invariant(), sys.dim(), dtype))
        .set("timeStep", Wire(time_step).json)
        .set("transitions", std::move(transitions));
    return json;
}

/// The fields of the one step of all flows.
void aux_step_fields(const cora::dynamics::alg::HybridStandard &alg, std::vector<Operand> &fields) {
    aux_require(alg.flow.size() == 1, "lean reach: one algorithm for every flow");
    if (const auto *poly = alg.flow.front().get<cora::dynamics::alg::Polynomialization>()) {
        fields.insert(fields.end(), {{"alg", "poly"},
                                     {"redFactor", poly->red_factor},
                                     {"rounds", poly->fuel},
                                     {"taylorTerms", poly->taylor_terms},
                                     {"zonotopeOrder", poly->zonotope_order}});
        return;
    }
    const auto *lin = alg.flow.front().get<cora::dynamics::alg::Linearization>();
    aux_require(lin != nullptr, "lean reach: alg::Linearization or alg::Polynomialization");
    fields.insert(fields.end(), {{"alg", "lin"},
                                 {"taylorTerms", lin->taylor_terms},
                                 {"zonotopeOrder", lin->zonotope_order},
                                 {"tensorOrder", lin->tensor_order}});
    if (lin->tensor_order == 3) {
        fields.insert(fields.end(), {{"errorOrder", lin->error_order},
                                     {"intermediateOrder", lin->intermediate_order}});
    }
}

/// A member with its error interval, where it is not zero, as generators.
CORA_FROM_NUMBERS cora::sets::Zonotope aux_with_error(const Zonotope &Z) {
    const auto [nominal, error] = Z.gather();
    const std::vector<double> lo = error.inf().data(), hi = error.sup().data();
    std::vector<double> r(lo.size());
    bool zero = true;
    for (std::size_t i = 0; i < r.size(); ++i) {
        r[i] = std::max(std::abs(lo[i]), std::abs(hi[i]));
        zero = zero && r[i] == 0.0;
    }
    if (zero) {
        return nominal;
    }
    const cora::Tensor box = cora::Tensor::from_data(r, {int64_t(r.size())}).diag();
    return cora::sets::Zonotope(nominal.center(),
                                cora::Tensor::concat({nominal.generators(), box}, -2));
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

/// The branches of a reply of the proven reach.
std::vector<HybridSoundBranch> aux_branches(const Reply &reply) {
    std::vector<HybridSoundBranch> branches;
    for (const Reply &b : reply.list("branches")) {
        HybridSoundBranch out{
            b.get<int64_t>("loc"), b.get<std::optional<int64_t>>("parent"), {}, {}};
        // the members of the set over each step
        for (const Reply &set : b.list("sets")) {
            std::vector<cora::sets::Zonotope> members;
            for (const Zonotope &Z : set.get<std::vector<Zonotope>>("Zs")) {
                members.push_back(aux_with_error(Z));
            }
            out.sets.push_back(std::move(members));
        }
        // the two ends of its time
        for (const std::vector<std::string> &t :
             b.get<std::vector<std::vector<std::string>>>("times")) {
            out.times.push_back({aux_time(t.at(0)), aux_time(t.at(1))});
        }
        branches.push_back(std::move(out));
    }
    return branches;
}

/// The fields of reachSound, or of reachSoundNonlinear where `nonlinear` comes back true.
std::vector<Operand> aux_sound_fields(const cora::dynamics::HybridAutomaton &HA,
                                      const cora::dynamics::HybridReachProblem &problem,
                                      const cora::dynamics::alg::HybridStandard &alg,
                                      const std::vector<std::optional<HybridWeight>> &weights,
                                      bool speed, int64_t fuel, bool &nonlinear) {
    // the steps reach t_final, as in HybridAutomaton::reach
    const cora::dynamics::alg::HybridStandard steps =
        on_horizon(alg, problem.t_final, problem.t_start);
    // the locations, all with linear or all with nonlinear flows
    const std::vector<HybridLocation> locations = aux_locations(HA, problem, steps);
    nonlinear = std::holds_alternative<cora::dynamics::NonlinearSys>(HA.locations().front().flow());
    Json list = Json::array();
    std::string dtype;
    for (std::size_t i = 0; i < locations.size(); ++i) {
        Wire w = nonlinear ? aux_expr_location(
                                 std::get<cora::dynamics::NonlinearSys>(HA.locations()[i].flow()),
                                 locations[i])
                           : aux_location(locations[i]);
        if (i < weights.size() && weights[i]) {
            w.json.set("P", Wire(Tensor::from(weights[i]->P)).json)
                .set("L", Wire(Tensor::from(weights[i]->L)).json)
                .set("a", Wire(weights[i]->a).json)
                .set("growth", Wire(weights[i]->growth).json);
        }
        dtype = w.dtype;
        list.push(std::move(w.json));
    }
    // the problem and the guards
    std::vector<Operand> fields = {
        {"locations", Wire(std::move(list), dtype)},
        {"startLoc", problem.start_location},
        {"R0", ZonoBundle(std::vector<Zonotope>{Zonotope(*problem.initial_set)})},
        {"tStart", problem.t_start},
        {"tFinal", problem.t_final},
        {"fuel", fuel}};
    if (!problem.final_locations.empty()) {
        fields.push_back({"finalLoc", problem.final_locations.front()});
    }
    aux_guard_fields(steps.guard_intersect, fields);
    // the steps: of the linearization, or of alg::Standard
    if (nonlinear) {
        const auto *lin = steps.flow.empty()
                              ? nullptr
                              : steps.flow.front().get<cora::dynamics::alg::Linearization>();
        aux_require(lin != nullptr && steps.flow.size() == 1,
                    "lean reach: one alg::Linearization for every flow");
        fields.push_back({"n", HA.dim()});
        fields.push_back({"p", 53});
        fields.push_back({"taylorTerms", lin->taylor_terms});
        fields.push_back({"zonotopeOrder", lin->zonotope_order});
        fields.push_back({"enlarge", 1.1});
    } else {
        const auto *standard =
            steps.flow.empty() ? nullptr : steps.flow.front().get<cora::dynamics::alg::Standard>();
        aux_require(standard != nullptr && steps.flow.size() == 1,
                    "lean reach: one alg::Standard for every flow");
        fields.push_back({"zonotopeOrder", standard->zonotope_order});
        fields.push_back({"checkFlow", steps.check_flow});
        fields.push_back({"curvature", speed ? "speed" : "matrix"});
    }
    return fields;
}


// The specifications ------------------------------------------------------------------------------

/// The specifications as `specs` of a proven reach: the set as halfspaces, its kind, the window and
/// the locations where it holds.
Wire aux_reach_specs(const std::vector<cora::dynamics::HybridSpecification> &specs) {
    Json list = Json::array();
    std::string dtype;
    for (const cora::dynamics::HybridSpecification &s : specs) {
        using cora::specification::SpecType;
        const SpecType type = s.spec.type();
        aux_require(type == SpecType::safe_set || type == SpecType::unsafe_set ||
                        type == SpecType::invariant,
                    "lean reach: safe sets, unsafe sets and invariants");
        // the set as halfspaces, its kind, and the window and locations that were given
        const Wire set(Polytope(cora::specification::priv_polytope_of(s.spec.set())));
        dtype = set.dtype;
        Json item = Json::object();
        item.set("set", set.json)
            .set("kind", type == SpecType::safe_set     ? "safeSet"
                         : type == SpecType::unsafe_set ? "unsafeSet"
                                                        : "invariant");
        if (s.spec.time()) {
            Json window = Json::object();
            window.set("lo", Wire(s.spec.time()->first).json)
                .set("hi", Wire(s.spec.time()->second).json);
            item.set("window", std::move(window));
        }
        if (!s.locations.empty()) {
            item.set("locations", Wire(s.locations).json);
        }
        list.push(std::move(item));
    }
    return {std::move(list), dtype};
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
    // the steps reach t_final, as in HybridAutomaton::reach
    const cora::dynamics::alg::HybridStandard steps =
        on_horizon(alg, problem.t_final, problem.t_start);
    // the locations with linear flows, the only ones that the op serves
    for (const cora::dynamics::Location &loc : HA.locations()) {
        aux_require(std::holds_alternative<cora::dynamics::LinearSys>(loc.flow()),
                    "lean reach: linear flows");
    }
    const std::vector<HybridLocation> locations = aux_locations(HA, problem, steps);
    // the bases of zonoGirard, one name each
    const auto *girard = std::get_if<cora::dynamics::alg::ZonoGirard>(&steps.guard_intersect);
    aux_require(girard && girard->enclose.size() == 1 &&
                    girard->enclose[0] != cora::dynamics::alg::Enclose::flow,
                "lean reach: zonoGirard with the one basis box or pca");
    const std::vector<std::string> names{
        girard->enclose[0] == cora::dynamics::alg::Enclose::box ? "box" : "pca"};
    // one alg::Standard for every flow (none: its defaults)
    const cora::dynamics::alg::Standard standard =
        steps.flow.empty() ? cora::dynamics::alg::Standard{}
                           : aux_standard_flow(steps.flow.front(), steps.flow.size());
    // the final location and the call
    std::optional<int64_t> final_loc;
    if (!problem.final_locations.empty()) {
        final_loc = problem.final_locations.front();
    }
    return reach(locations, problem.start_location, *problem.initial_set, problem.t_start,
                 problem.t_final, standard.taylor_terms, standard.zonotope_order, final_loc,
                 steps.check_flow, names);
}


// The proven reach --------------------------------------------------------------------------------

std::vector<HybridSoundBranch> HybridAutomaton::reach_sound(
    const cora::dynamics::HybridAutomaton &HA, const cora::dynamics::HybridReachProblem &problem,
    const cora::dynamics::alg::HybridStandard &alg,
    const std::vector<std::optional<HybridWeight>> &weights, bool speed, int64_t fuel) {
    bool nonlinear = false;
    const std::vector<Operand> fields =
        aux_sound_fields(HA, problem, alg, weights, speed, fuel, nonlinear);
    // the branches of the operation of the class of the flows
    return nonlinear ? aux_branches(ask("hybridAutomaton.reachSoundNonlinear", fields))
                     : aux_branches(ask("hybridAutomaton.reachSound", fields));
}

bool HybridAutomaton::verified_sound(const cora::dynamics::HybridAutomaton &HA,
                                     const cora::dynamics::HybridReachProblem &problem,
                                     const cora::dynamics::alg::HybridStandard &alg,
                                     const std::vector<cora::dynamics::HybridSpecification> &specs,
                                     const std::vector<std::optional<HybridWeight>> &weights,
                                     bool speed, int64_t fuel) {
    bool nonlinear = false;
    std::vector<Operand> fields =
        aux_sound_fields(HA, problem, alg, weights, speed, fuel, nonlinear);
    fields.push_back({"specs", aux_reach_specs(specs)});
    return ask(nonlinear ? "hybridAutomaton.reachSoundNonlinear" : "hybridAutomaton.reachSound",
               fields)
        .get<bool>("verified");
}

std::vector<HybridPolyBranch>
HybridAutomaton::reach_sound_poly(const cora::dynamics::HybridAutomaton &HA,
                                  const cora::dynamics::HybridReachProblem &problem,
                                  const cora::dynamics::alg::HybridStandard &alg, int64_t fuel) {
    // the steps reach t_final, as in HybridAutomaton::reach
    const cora::dynamics::alg::HybridStandard steps =
        on_horizon(alg, problem.t_final, problem.t_start);
    // the locations, each with its step size
    Json list = Json::array();
    std::string dtype;
    for (std::size_t i = 0; i < HA.locations().size(); ++i) {
        list.push(aux_region_location(HA.locations()[i], problem, i,
                                      steps.time_step[steps.time_step.size() == 1 ? 0 : i], dtype));
    }
    // the problem, the steps and the guards; the precision of the roots is that of a double
    const cora::sets::PolyZonotope R0 = problem.initial_poly_set
                                            ? *problem.initial_poly_set
                                            : cora::sets::PolyZonotope(*problem.initial_set);
    std::vector<Operand> fields = {{"n", HA.dim()},
                                   {"locations", Wire(std::move(list), dtype)},
                                   {"startLoc", problem.start_location},
                                   {"R0", PolyZonotope(R0)},
                                   {"tStart", problem.t_start},
                                   {"tFinal", problem.t_final},
                                   {"p", 53},
                                   {"checkFlow", steps.check_flow},
                                   {"fuel", fuel}};
    if (!problem.final_locations.empty()) {
        fields.push_back({"finalLoc", problem.final_locations.front()});
    }
    aux_guard_fields(steps.guard_intersect, fields);
    aux_step_fields(steps, fields);
    if (steps.guard_split != 0) {
        fields.push_back({"guardSplit", steps.guard_split});
    }
    // the branches
    std::vector<HybridPolyBranch> branches;
    for (const Reply &b : ask("hybridAutomaton.reachSoundPoly", fields).list("branches")) {
        HybridPolyBranch out{b.get<int64_t>("loc"),
                             b.get<std::optional<int64_t>>("parent"),
                             b.get<std::vector<PolyZonotope>>("sets"),
                             {}};
        for (const std::vector<std::string> &t :
             b.get<std::vector<std::vector<std::string>>>("times")) {
            out.times.push_back({aux_time(t.at(0)), aux_time(t.at(1))});
        }
        branches.push_back(std::move(out));
    }
    return branches;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
