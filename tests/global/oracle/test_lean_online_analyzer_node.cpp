// test_lean_online_analyzer_node - a node of the online analyzer against CORALean
//
// A node of every kind, constructed and then changed by random observations (final and tentative),
// by the intervals that its parents have taken, by new parents and children and by propagations
// from children: its signal, its propagated intervals, its parents, children and tentative
// observations after every step, and the interval a propagation tells the children, are the
// oracle's (onlineReachSetAnalyzer.node: OnlineAnalyzerNode.mk?, observeSetFloat,
// setPropagatedFloat, addParent, addChild, propagateFloat), bit for bit. Where one side refuses a
// step, the other does.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/onlineAnalyzerNode.m:onlineAnalyzerNode
// ORACLE: specification/onlineAnalyzerNode.m:observeSet
// ORACLE: specification/onlineAnalyzerNode.m:setPropagated
// ORACLE: specification/onlineAnalyzerNode.m:addParent
// ORACLE: specification/onlineAnalyzerNode.m:addChild [query]
// ORACLE: specification/onlineAnalyzerNode.m:propagate

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/analyzer.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "oracle_testing.h"
#include "signal_oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A whole number in [0, k).
int aux_pick(oracle::Random &rnd, int k) {
    return std::min(k - 1, static_cast<int>(rnd.uniform(0.0, static_cast<double>(k))));
}

/// A random box of dimension 2 in [-1, 1.6]^2.
Interval aux_box(oracle::Random &rnd) {
    std::vector<double> lo, hi;
    for (int i = 0; i < 2; ++i) {
        lo.push_back(rnd.uniform(-1.0, 0.5));
        hi.push_back(lo.back() + rnd.uniform(0.1, 1.1));
    }
    return Interval(Tensor::from_data(lo, {2}), Tensor::from_data(hi, {2}));
}

/// Whole numbers on the wire.
cora::Json aux_ints(const std::vector<int64_t> &v) {
    cora::Json out = cora::Json::array();
    for (const int64_t k : v) {
        out.push(cora::Json(k));
    }
    return out;
}

/// Whether the node's fields are those of the oracle's state.
bool aux_same(const OnlineAnalyzerNode &node, const cora::Json &state) {
    cora::Json prop = signal_oracle::wire(node.prop());
    bool same = signal_oracle::wire(node.signal()) == state.at("signal") &&
                prop == state.at("prop") && aux_ints(node.parents()) == state.at("parents") &&
                aux_ints(node.children()) == state.at("children");
    if (node.type() == OnlineNodeType::ap) {
        same = same &&
               signal_oracle::wire(node.tentative().can_be_true()) == state.at("canBeTrue") &&
               signal_oracle::wire(node.tentative().can_be_false()) == state.at("canBeFalse");
    }
    return same;
}

/// A random interval of time in quarters after `from`, open or closed.
StlInterval aux_window(oracle::Random &rnd, int from) {
    const int lo = from + aux_pick(rnd, 3), length = 1 + aux_pick(rnd, 3);
    return {0.25 * lo, 0.25 * (lo + length), aux_pick(rnd, 2) == 0, aux_pick(rnd, 2) == 0};
}

/// A child of the node 2: a constant or an ap node with some observations, on both sides.
std::pair<OnlineAnalyzerNode, cora::Json> aux_child(oracle::Random &rnd, int64_t idx) {
    const int pick = aux_pick(rnd, 4);
    const OnlineNodeType type = pick == 0   ? OnlineNodeType::true_
                                : pick == 1 ? OnlineNodeType::false_
                                            : OnlineNodeType::ap;
    cora::Json out = cora::Json::object();
    out.set("kind", pick == 0 ? "true" : pick == 1 ? "false" : "ap").set("idx", cora::Json(idx));
    std::optional<AtomicProposition> ap;
    if (type == OnlineNodeType::ap) {
        ap.emplace(Set(aux_box(rnd)), std::nullopt, std::vector<int64_t>{});
        out.set("ap", lean::aps_json(std::map<std::string, AtomicProposition>{{"p", *ap}})[0]);
    }
    OnlineAnalyzerNode child(type, idx, {2}, true, ap, std::nullopt);
    cora::Json steps = cora::Json::array();
    int time = 0;
    // an ap child has seen some sets
    for (int k = 0; type == OnlineNodeType::ap && k < 4; ++k) {
        const Interval S = aux_box(rnd);
        const StlInterval I = aux_window(rnd, time);
        time += 1 + aux_pick(rnd, 3);
        cora::Json step = cora::Json::object();
        step.set("I", lean::stl_json(I)).set("loc", cora::Json(int64_t(1)));
        step.set("set", lean::Interval(S).to_json());
        steps.push(step);
        try {
            child.observe_set(Set(S), I, 0, false);
        } catch (const std::exception &) {
            // a refused observation leaves the node as it was on both sides
            continue;
        }
    }
    out.set("steps", steps);
    return {child, out};
}

/// The number of children a propagation of the node gets.
int aux_arity(oracle::Random &rnd, OnlineNodeType type) {
    switch (type) {
    case OnlineNodeType::not_:
        return 1;
    case OnlineNodeType::and_:
    case OnlineNodeType::or_:
        return 1 + aux_pick(rnd, 3);
    case OnlineNodeType::until:
        return 2;
    default:
        return 0;
    }
}

/// A new parent or child on both sides.
void aux_grow(oracle::Random &rnd, OnlineAnalyzerNode &next, cora::Json &step,
              std::vector<int> &taken) {
    if (aux_pick(rnd, 2) == 0) {
        const auto parent = static_cast<int64_t>(taken.size());
        step.set("do", "addParent").set("parent", cora::Json(parent));
        next.add_parent(parent);
        taken.push_back(0);
    } else {
        const int64_t child = 3 + aux_pick(rnd, 5);
        step.set("do", "addChild").set("child", cora::Json(child));
        next.add_child(child);
    }
}

/// A propagation from new children on both sides; the interval it tells them.
std::optional<StlInterval> aux_propagate(oracle::Random &rnd, OnlineAnalyzerNode &next,
                                         cora::Json &step) {
    std::vector<FourValuedSignal> signals;
    cora::Json children = cora::Json::array();
    for (int i = 0, k = aux_arity(rnd, next.type()); i < k; ++i) {
        auto [child, json] = aux_child(rnd, 3 + i);
        signals.push_back(child.signal());
        children.push(json);
    }
    const StlInterval valid = aux_window(rnd, aux_pick(rnd, 6));
    step.set("do", "propagate").set("I", lean::stl_json(valid)).set("children", children);
    return next.propagate(signals, valid);
}

/// One node and its steps.
void aux_case(oracle::Random &rnd, OnlineNodeType type, const std::string &kind) {
    const int parents_count = 1 + aux_pick(rnd, 2);
    std::vector<int64_t> parents;
    cora::Json parents_json = cora::Json::array();
    for (int i = 0; i < parents_count; ++i) {
        parents.push_back(i);
        parents_json.push(cora::Json(int64_t(i)));
    }
    // its proposition or its window, by its kind
    const bool drop = aux_pick(rnd, 2) == 0;
    std::optional<AtomicProposition> ap;
    std::optional<StlInterval> window;
    cora::Json request_ap, request_interval;
    if (type == OnlineNodeType::ap) {
        std::vector<int64_t> locs;
        if (aux_pick(rnd, 3) == 0) {
            locs = {1};
        }
        ap.emplace(Set(aux_box(rnd)), std::nullopt, locs);
        request_ap = lean::aps_json(std::map<std::string, AtomicProposition>{{"p", *ap}})[0];
    }
    if (type == OnlineNodeType::until) {
        window = StlInterval(0.25, 1.0);
        request_interval = lean::stl_json(*window);
    }
    // CORA.cpp's node of the same arguments
    OnlineAnalyzerNode node(type, 2, parents, drop, ap, window);
    // the steps, applied to CORA.cpp's node and listed for the oracle's
    cora::Json steps = cora::Json::array();
    std::vector<std::optional<OnlineAnalyzerNode>> states = {node};
    std::vector<std::optional<cora::Json>> told = {std::nullopt};
    int time = 0;
    std::vector<int> taken(std::size_t(parents_count), 0);
    // twelve random steps
    for (int k = 0; k < 12; ++k) {
        const int what = aux_pick(rnd, 7);
        const bool observes = what < 3;
        cora::Json step = cora::Json::object();
        OnlineAnalyzerNode next = node;
        bool raised = false;
        std::optional<cora::Json> tells;
        // grow, propagate, observe or take from a parent
        if (what == 6) {
            aux_grow(rnd, next, step, taken);
        } else if (what == 5) {
            const std::optional<StlInterval> I = aux_propagate(rnd, next, step);
            tells = I ? signal_oracle::wire(std::vector<StlInterval>{*I}) : cora::Json();
        } else if (observes) {
            const Interval S = aux_box(rnd);
            const StlInterval I = aux_window(rnd, time);
            time += 1 + aux_pick(rnd, 3);
            const int64_t loc = aux_pick(rnd, 2);
            const bool tentative = aux_pick(rnd, 3) == 0;
            step.set("do", "observeSet")
                .set("I", lean::stl_json(I))
                .set("loc", cora::Json(loc + 1));
            step.set("set", lean::Interval(S).to_json()).set("tentative", cora::Json(tentative));
            // the observation on CORA.cpp's node
            try {
                next.observe_set(Set(S), I, loc, tentative);
            } catch (const std::exception &) {
                raised = true;
            }
        } else {
            // a parent takes a time from the start on, sometimes less than it had
            const int parent = aux_pick(rnd, static_cast<int>(taken.size()));
            const int to = std::max(1, taken[std::size_t(parent)] + aux_pick(rnd, 5) - 1);
            const StlInterval I(0.0, 0.25 * to, true, aux_pick(rnd, 2) == 0);
            step.set("do", "setPropagated").set("parent", cora::Json(int64_t(parent)));
            step.set("I", lean::stl_json(I));
            try {
                next.set_propagated(parent, I);
                taken[std::size_t(parent)] = to;
            } catch (const std::exception &) {
                raised = true;
            }
        }
        steps.push(step);
        // the state of CORA.cpp's node after the step
        if (raised) {
            states.emplace_back(std::nullopt);
        } else {
            node = next;
            states.emplace_back(node);
        }
        told.push_back(tells);
    }
    // the oracle's run of the same steps, state by state
    std::vector<lean::Operand> operands = {
        {"n", lean::Wire(2)},       {"kind", lean::Wire(cora::Json(kind), "")},
        {"idx", lean::Wire(2)},     {"parents", lean::Wire(parents_json, "")},
        {"drop", lean::Wire(drop)}, {"steps", lean::Wire(steps, "")}};
    if (ap) {
        operands.push_back({"ap", lean::Wire(request_ap, "")});
    }
    if (window) {
        operands.push_back({"interval", lean::Wire(request_interval, "")});
    }
    const cora::Json theirs =
        lean::ask("onlineReachSetAnalyzer.node", operands).get<cora::Json>("states");
    // state by state: refusals, nodes and what a propagation told the children
    test::check(theirs.size() == states.size(), kind + ": a state per step");
    for (std::size_t i = 0; i < states.size() && i < theirs.size(); ++i) {
        const std::string name = kind + ", step " + std::to_string(i);
        if (!states[i]) {
            test::check(theirs[i].is_null(), name + ": both refuse");
        } else {
            test::check(!theirs[i].is_null() && aux_same(*states[i], theirs[i]),
                        name + ": the oracle's node " + theirs[i].dump());
            if (told[i]) {
                test::check(theirs[i].at("conclusive") == *told[i],
                            name + ": the interval told the children " + theirs[i].dump());
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("onlineReachSetAnalyzer.node", [](oracle::Random &rnd) {
            const std::vector<std::pair<OnlineNodeType, std::string>> kinds = {
                {OnlineNodeType::true_, "true"}, {OnlineNodeType::false_, "false"},
                {OnlineNodeType::ap, "ap"},      {OnlineNodeType::not_, "not"},
                {OnlineNodeType::and_, "and"},   {OnlineNodeType::or_, "or"},
                {OnlineNodeType::until, "until"}};
            for (int i = 0; i < 12; ++i) {
                for (const auto &[type, kind] : kinds) {
                    aux_case(rnd, type, kind);
                }
                aux_case(rnd, OnlineNodeType::ap, "ap");
                aux_case(rnd, OnlineNodeType::ap, "ap");
            }
        });
    }
    return test::finish("test_lean_online_analyzer_node");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
