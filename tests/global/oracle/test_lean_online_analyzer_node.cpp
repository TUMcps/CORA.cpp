// test_lean_online_analyzer_node - a node of the online analyzer against CORALean
//
// A node of every kind, constructed and then changed by random observations (final and tentative)
// and by the intervals that its parents have taken: its signal, its propagated intervals and its
// tentative observations after every step are the oracle's (onlineReachSetAnalyzer.node:
// OnlineAnalyzerNode.mk?, observeSetFloat, setPropagatedFloat), bit for bit. Where one side
// refuses a step, the other does.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/onlineAnalyzerNode.m:onlineAnalyzerNode
// ORACLE: specification/onlineAnalyzerNode.m:observeSet
// ORACLE: specification/onlineAnalyzerNode.m:setPropagated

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

/// Whether the node's fields are those of the oracle's state.
bool aux_same(const OnlineAnalyzerNode &node, const cora::Json &state) {
    cora::Json prop = signal_oracle::wire(node.prop());
    bool same =
        signal_oracle::wire(node.signal()) == state.at("signal") && prop == state.at("prop");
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
    OnlineAnalyzerNode node(type, 2, parents, drop, ap, window);
    // the steps, applied to CORA.cpp's node and listed for the oracle's
    cora::Json steps = cora::Json::array();
    std::vector<std::optional<OnlineAnalyzerNode>> states = {node};
    int time = 0;
    std::vector<int> taken(std::size_t(parents_count), 0);
    // eight random steps
    for (int k = 0; k < 8; ++k) {
        const bool observes = aux_pick(rnd, 3) != 0;
        cora::Json step = cora::Json::object();
        OnlineAnalyzerNode next = node;
        bool raised = false;
        if (observes) {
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
            const int parent = aux_pick(rnd, parents_count);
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
        if (raised) {
            states.emplace_back(std::nullopt);
        } else {
            node = next;
            states.emplace_back(node);
        }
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
    test::check(theirs.size() == states.size(), kind + ": a state per step");
    for (std::size_t i = 0; i < states.size() && i < theirs.size(); ++i) {
        const std::string name = kind + ", step " + std::to_string(i);
        if (!states[i]) {
            test::check(theirs[i].is_null(), name + ": both refuse");
        } else {
            test::check(!theirs[i].is_null() && aux_same(*states[i], theirs[i]),
                        name + ": the oracle's node " + theirs[i].dump());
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
