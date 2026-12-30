// test_lean_nn_verify_strategies - verify's verdict from what its strategies answer or raise
//
// Boundings and attacks of the caller that answer a fixed verdict and point, or raise. The sets
// hold a counterexample that neuralNetwork.isCounterexample accepts, so "unsat" is right only as
// the answer of a bounding that took the network, and "sat" only with a point that the check
// accepts. An error in any step, a refusal, a point of no or of another dimension and a chunk that
// is missing leave the verdict open. The order of the steps, their options and their deadlines are
// compared as well; those checks have no number of the oracle's.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify has no strategies of the caller
// ORACLE: coracpp/neuralNetwork/verify_loop
// ORACLE: coracpp/neuralNetwork/verify_case_chunks

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn_graph_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kTime = 100.0;
/// A counterexample of y = 2 x <= 0.5 on [0, 1] and its output, and a point that is none.
const Vec kUnsafe{0.125}, kOutput{0.25}, kSafe{0.75};


// The problem -------------------------------------------------------------------------------------

/// The network y = 2 x.
NeuralNetwork aux_network(Activation act = Activation::identity) {
    return {cora::nn::detail::Pairs{}, {{Tensor({{2.0}}), Tensor::zeros({1})}}, {act}};
}

/// C boxes [0, 1] with the unsafe sets y <= b_k.
NnProperty aux_property(const Vec &b) {
    const auto C = int64_t(b.size());
    NnProperty p;
    p.lo = Tensor::zeros({C, 1});
    p.hi = Tensor::ones({C, 1});
    p.A = Tensor::ones({C, 1, 1});
    p.b = Tensor::from_data(b, {C, 1});
    for (int64_t k = 0; k < C; ++k) {
        p.poly_case.push_back(k);
    }
    return p;
}

/// Whether the oracle accepts the point as a counterexample of the property.
bool aux_accepts(const NnProperty &p, const Vec &x) {
    return lean::is_counterexample(aux_graph(aux_network(), {false}), Tensor::from_data(x, {1}),
                                   p.lo, p.hi, p.A.squeeze(1), p.b, 1, p.poly_case);
}


// The strategies ----------------------------------------------------------------------------------

/// What the strategies do, per call of the kind, the last entry for all later ones; and their log.
struct Script {
    /// Whether the bounding takes the network.
    std::vector<std::function<bool()>> prepare;
    /// The bounding's answer; the point goes into the vector.
    std::vector<std::function<std::string(Vec &)>> bound;
    /// The attack's point.
    std::vector<std::function<Vec()>> attack;
    /// The steps that ran: "bound <max_verif_iter>" and "attack <rounds>".
    std::vector<std::string> steps = {};
    /// The deadline that each step got, and the problem's.
    std::vector<double> deadlines = {}, problems = {};
    /// The calls of each kind so far.
    std::size_t prepared = 0, bounded = 0, attacked = 0;
    /// The boxes of the problem that each preparation got.
    std::vector<int64_t> boxes = {};
};

/// The entry of the call number n.
template <class F>
const F &aux_entry(const std::vector<F> &all, std::size_t n) {
    return all[n < all.size() ? n : all.size() - 1];
}

/// The bounding of a script.
struct Scripted : Bounding {
    Scripted(Script &of, int64_t max_iter) : script(of), iterations(max_iter) {}
    bool prepare(NnProblem &problem) override {
        script.boxes.push_back(problem.box_case.shape()[0]);
        return aux_entry(script.prepare, script.prepared++)();
    }
    std::string branch_and_bound(NnProblem &problem, double deadline,
                                 std::map<std::string, double> &, AttackResult &found) override {
        script.steps.push_back("bound " + std::to_string(iterations));
        script.deadlines.push_back(deadline);
        script.problems.push_back(problem.deadline);
        found.y = {-1e9};
        return aux_entry(script.bound, script.bounded++)(found.x);
    }
    Script &script;
    int64_t iterations;
};

/// The attack of a script.
struct ScriptedAttack : Attack {
    explicit ScriptedAttack(Script &of) : script(of) {}
    AttackResult run(NnProblem &problem, double deadline, int64_t rounds) override {
        script.steps.push_back("attack " + std::to_string(rounds));
        script.deadlines.push_back(deadline);
        script.problems.push_back(problem.deadline);
        AttackResult r;
        r.x = aux_entry(script.attack, script.attacked++)();
        r.y = {-1e9};
        return r;
    }
    Script &script;
};

/// The answer of a bounding, with a point.
std::function<std::string(Vec &)> aux_says(const std::string &answer, const Vec &x = {}) {
    return [=](Vec &point) {
        point = x;
        return answer;
    };
}

/// The same answer after the point is set, but the step raises.
template <class E>
std::function<std::string(Vec &)> aux_raises(const E &error) {
    return [=](Vec &point) -> std::string {
        point = kSafe;
        throw error;
    };
}

/// An attack that answers the point.
std::function<Vec()> aux_finds(const Vec &x) {
    return [=] { return x; };
}

/// A bounding that takes the network (or not).
std::function<bool()> aux_takes(bool takes) {
    return [=] { return takes; };
}

/// The options that name the scripted strategies.
NnVerifyOptions aux_options(const std::string &order, bool root_check) {
    NnVerifyOptions o;
    o.bounding_method = o.falsification_method = "scripted";
    o.falsification_order = order;
    o.root_check_first = root_check;
    o.max_verif_iter = 7;
    return o;
}

/// verify on the property with the script's strategies.
NnVerifyResult aux_run(Script &script, const NnProperty &p, const NnVerifyOptions &o,
                       const ConfirmFn &confirm = nullptr) {
    register_bounding("scripted", [&](const NnVerifyOptions &given) {
        return std::make_unique<Scripted>(script, given.max_verif_iter);
    });
    register_attack("scripted", [&](const NnVerifyOptions &) {
        return std::make_unique<ScriptedAttack>(script);
    });
    // an error of verify's own is a verdict to compare with, another one goes on to the caller
    try {
        return aux_network().verify(p, kTime, o, confirm);
    } catch (const Error &error) {
        NnVerifyResult raised;
        raised.status = "raised " + std::string(error.identifier());
        return raised;
    } catch (const std::bad_alloc &) {
        NnVerifyResult raised;
        raised.status = "raised bad_alloc";
        return raised;
    }
}

/// A count of the statistics, 0 if it is not there.
double aux_count(const NnVerifyResult &r, const std::string &name) {
    const auto at = r.stats.find(name);
    return at == r.stats.end() ? 0.0 : at->second;
}

/// The errors that leave a step's verdict open, with the count that they leave in the statistics.
struct Failure {
    std::string name, prepare, attack, bound;
    std::function<void()> raise;
};
std::vector<Failure> aux_failures() {
    return {
        {"out of memory", "prepare_oom", "attack_oom", "bab_oom", [] { throw std::bad_alloc(); }},
        {"the deadline", "", "attack_cut", "bab_cut", [] { check_deadline(-kInf); }},
        {"the float range", "fallback_out_of_range", "", "bab_out_of_range",
         [] { throw Error(Error::out_of_float_range, "a bound beyond the range"); }},
    };
}


// The checks --------------------------------------------------------------------------------------

/// "sat" only with a point that the check accepts, and with that point's output.
void aux_check_points(const NnProperty &p) {
    for (const std::string order : {"attack-first", "bound-first"}) {
        for (const bool root : {false, true}) {
            const NnVerifyOptions o = aux_options(order, root);
            const std::string what = order + (root ? ", root check" : "") + ": ";
            // no point, one of another dimension, one that is no counterexample
            for (const Vec &x : {Vec{}, Vec{0.125, 0.125}, kSafe}) {
                Script s{{aux_takes(true)}, {aux_says("sat", x)}, {aux_finds(x)}};
                const NnVerifyResult r = aux_run(s, p, o);
                test::check(r.status == "unknown" && r.x.empty() && r.y.empty(),
                            what + "a point of " + std::to_string(x.size()) + " is refused");
            }
            // the bounding's and the attack's counterexample
            for (const bool bounds : {false, true}) {
                Script s{{aux_takes(true)},
                         {bounds ? aux_says("sat", kUnsafe) : aux_says("unknown")},
                         {aux_finds(bounds ? Vec{} : kUnsafe)}};
                const NnVerifyResult r = aux_run(s, p, o);
                test::check(r.status == "sat" && r.x == kUnsafe && r.y == kOutput,
                            what + "a counterexample is taken, with its output");
                test::check(aux_count(r, "checks") == 1, what + "and checked once");
            }
        }
    }
    // the float32 number next to the box's end 0.3 lies outside: the answer is the end itself
    NnProperty q = p;
    q.hi = Tensor({{0.3}});
    q.A = q.A.negative();
    q.b = Tensor({{-0.6}});
    const Vec next{double(float(0.3))};
    test::check(aux_accepts(q, {0.3}) && !aux_accepts(q, next),
                "the box's end, not the next number");
    Script s{{aux_takes(true)}, {aux_says("unknown")}, {aux_finds(next)}};
    const NnVerifyResult r = aux_run(s, q, aux_options("bound-first", false));
    test::check(r.status == "sat" && r.x == Vec{0.3} && r.y == Vec{0.6},
                "the point that was checked is the answer");
}

/// An error in a step leaves the verdict open, and is counted; another error is the caller's.
void aux_check_errors(const NnProperty &p) {
    // the answer after an error would be wrong: "unsat" on a set with a counterexample
    const auto unknown = [&](const std::string &what, Script s, const NnVerifyOptions &o,
                             const std::string &count) {
        const NnVerifyResult r = aux_run(s, p, o);
        test::check(r.status == "unknown", what + ": the verdict stays open");
        test::check(count.empty() || aux_count(r, count) > 0, what + ": counted as " + count);
    };
    for (const Failure &f : aux_failures()) {
        // the steps that raise it: the bounding, the attack and the preparation
        const auto bound = [&](Vec &x) -> std::string {
            x = kSafe;
            f.raise();
            return "unsat";
        };
        const auto attack = [&]() -> Vec {
            f.raise();
            return kSafe;
        };
        const auto prepare = [&]() -> bool {
            f.raise();
            return true;
        };
        for (const std::string order : {"attack-first", "bound-first"}) {
            const NnVerifyOptions o = aux_options(order, false);
            const std::string what = f.name + ", " + order;
            unknown(what + ", bounding", {{aux_takes(true)}, {bound}, {aux_finds({})}}, o, f.bound);
            if (!f.attack.empty()) {
                unknown(what + ", attack", {{aux_takes(true)}, {aux_says("unknown")}, {attack}}, o,
                        f.attack);
            }
            // a bounding whose preparation raised is not asked
            if (!f.prepare.empty()) {
                unknown(what + ", prepare", {{prepare}, {aux_says("unsat")}, {aux_finds({})}}, o,
                        f.prepare);
            }
        }
        // the root check: its error leaves the verdict to the later steps
        const NnVerifyOptions o = aux_options("attack-first", true);
        unknown(f.name + ", root check",
                {{aux_takes(true)}, {bound, aux_says("unknown")}, {aux_finds({})}}, o, "");
    }
    // a point whose check raises is no counterexample
    int calls = 0;
    const ConfirmFn confirm = [&](const Vec &) -> std::optional<Vec> {
        ++calls;
        throw std::bad_alloc();
    };
    Script s{{aux_takes(true)}, {aux_says("sat", kSafe)}, {aux_finds(kSafe)}};
    const NnVerifyResult r = aux_run(s, p, aux_options("attack-first", true), confirm);
    test::check(r.status == "unknown" && r.x.empty() && calls == 4,
                "a check that raises accepts nothing");
}

/// An error that is none of these reaches the caller from every step.
void aux_check_other_errors(const NnProperty &p) {
    const std::logic_error other("another error");
    const auto bound = aux_raises(other);
    const auto attack = [&]() -> Vec { throw other; };
    const auto prepare = [&]() -> bool { throw other; };
    const std::vector<std::pair<std::string, Script>> scripts{
        {"prepare", {{prepare}, {aux_says("unknown")}, {aux_finds({})}}},
        {"bounding", {{aux_takes(true)}, {bound}, {aux_finds({})}}},
        {"first bounding", {{aux_takes(true)}, {bound, aux_says("unknown")}, {aux_finds({})}}},
        {"attack", {{aux_takes(true)}, {aux_says("unknown")}, {attack}}},
    };
    for (const auto &[what, script] : scripts) {
        for (const bool root : {false, true}) {
            bool reached = false;
            Script s = script;
            try {
                aux_run(s, p, aux_options("attack-first", root));
            } catch (const std::logic_error &error) {
                reached = std::string(error.what()).find("another error") != std::string::npos;
            }
            test::check(reached, what + ": another error reaches the caller");
        }
    }
}

/// A bounding that does not take the network is not asked, in the root check either.
void aux_check_refusals(const NnProperty &p) {
    for (const std::string order : {"attack-first", "bound-first"}) {
        Script s{{aux_takes(false)}, {aux_says("unsat")}, {aux_finds({})}};
        const NnVerifyResult r = aux_run(s, p, aux_options(order, true));
        const bool named = std::any_of(r.fallbacks.begin(), r.fallbacks.end(), [](const auto &f) {
            return f.replaced == "the bounding" && f.by == "the attack alone";
        });
        test::check(r.status == "unknown" && s.bounded == 0 && s.prepared == 1 &&
                        aux_count(r, "fallback_attack_alone") == 1 && named,
                    order + ": a bounding that does not take the network is not asked");
    }
    // taken at first, refused by the root check's own bounding
    Script s{{aux_takes(true), aux_takes(false)}, {aux_says("unknown")}, {aux_finds({})}};
    const NnVerifyResult r = aux_run(s, p, aux_options("attack-first", true));
    test::check(r.status == "unknown" && s.bounded == 1, "a refused root check proves nothing");
}

/// The order of the steps, their rounds and iterations, and the deadlines that they get.
void aux_check_order(const NnProperty &p) {
    const auto steps = [&](const std::string &what, const std::string &order, bool root, bool takes,
                           const std::vector<std::string> &expected) {
        Script s{{aux_takes(takes)}, {aux_says("unknown")}, {aux_finds({})}};
        NnVerifyOptions o = aux_options(order, root);
        o.attack_time_share = 0.25;
        o.attack_first_rounds = 5;
        const double start = now_seconds();
        const NnVerifyResult r = aux_run(s, p, o);
        test::check(r.status == "unknown" && s.steps == expected, what + ": the steps");
        test::check(s.deadlines == s.problems, what + ": the problem's deadline is the step's");
        // the first attack has its share of the time, every other step all of it
        for (std::size_t i = 0; i < s.steps.size(); ++i) {
            const double share = s.steps[i] == "attack 5" ? 0.25 : 1.0;
            const double at = s.deadlines[i] - (start + share * kTime);
            test::check(at >= 0 && at < 0.1 * kTime, what + ": the deadline of " + s.steps[i]);
        }
    };
    steps("attack first", "attack-first", false, true, {"attack 5", "bound 7", "attack -1"});
    steps("root check", "attack-first", true, true,
          {"bound 1", "attack 5", "bound 7", "attack -1"});
    steps("bound first", "bound-first", true, true, {"bound 7", "attack -1"});
    steps("attack alone", "attack-first", true, false, {"attack -1", "attack -1"});
}

/// The bounding's proof is the verdict: at once, before a later attack.
void aux_check_proofs() {
    // no point of [0, 1] has y <= -1
    const NnProperty p = aux_property({-1.0});
    test::check(!aux_accepts(p, kUnsafe), "the point is none of the safe set");
    for (const std::string order : {"attack-first", "bound-first"}) {
        for (const bool root : {false, true}) {
            Script s{{aux_takes(true)}, {aux_says("unsat")}, {aux_finds(kUnsafe)}};
            const NnVerifyResult r = aux_run(s, p, aux_options(order, root));
            const bool first = order == "attack-first";
            test::check(r.status == "unsat" && r.x.empty() &&
                            s.attacked == (first && !root ? 1U : 0U) &&
                            aux_count(r, "checks") == double(s.attacked),
                        order + (root ? ", root check" : "") + ": the proof ends the run");
        }
    }
}

/// The chunks of a problem: "unsat" only where every case was in a verified chunk.
void aux_check_chunks() {
    // the last of three cases has the counterexample; then none has one
    const NnProperty open = aux_property({-1.0, -1.0, 0.5}), safe = aux_property({-1, -1, -1});
    test::check(aux_accepts(open, kUnsafe) && !aux_accepts(safe, kUnsafe),
                "the last case has the counterexample");
    const NeuralNetwork nn = aux_network();
    std::unique_ptr<NnProblem> problem;
    AttackResult found;
    // the chunks run until the deadline given, whatever the problem's
    const auto verdict = [&](const NnProperty &p, const std::vector<std::vector<int64_t>> &chunks,
                             double deadline = kInf, int64_t budget = 0) {
        NnVerifyOptions o = cora_vnncomp_options("chunks");
        if (budget > 0) {
            o.max_verif_iter = 1;
            o.bab_falsification_method = "center";
        }
        problem = std::make_unique<NnProblem>(nn, p, o, nullptr);
        problem->deadline = -kInf;
        if (budget > 0) {
            problem->batch_memory_budget = budget;
        }
        std::map<std::string, double> stats;
        found = AttackResult();
        return priv_verify_chunks(*problem, chunks, deadline, stats, found);
    };
    // chunks that leave out the last case prove nothing of it
    const std::vector<std::vector<std::vector<int64_t>>> missing{
        {}, {{}}, {{0, 1}}, {{0}, {1}}, {{1}, {}, {0}}, {{0}, {0}, {1}}};
    for (const auto &chunks : missing) {
        const std::string what = std::to_string(chunks.size()) + " chunks without the last case";
        test::check(verdict(open, chunks) == "unknown", what + ": open");
        test::check(verdict(safe, chunks) == "unknown", what + ", all safe: open");
    }
    test::check(verdict(open, {{0, 1}, {2}}) == "sat" && aux_accepts(open, found.x),
                "the chunk with the counterexample");
    test::check(problem->confirmed == found.x && problem->confirm_calls > 0,
                "the chunk's checks are the problem's");
    // two open cases, memory for a point at a time: the second center is a counterexample
    test::check(verdict(aux_property({0.5, 1.5}), {{0, 1}}, kInf, 1000) == "sat",
                "every point of a chunk is evaluated");
    test::check(verdict(safe, {{0, 1}, {2}}) == "unsat" &&
                    verdict(safe, {{2}, {}, {1, 0}}) == "unsat",
                "every case in a verified chunk");
    // no chunk starts after the deadline
    bool late = false;
    try {
        verdict(safe, {{}}, -kInf);
    } catch (const Error &error) {
        late = is_deadline(error);
    }
    test::check(late, "no chunk after the deadline");
}

/// A property of more cases than a chunk holds: verify asks the bounding chunk by chunk.
void aux_check_many_cases() {
    // no case has a counterexample
    const NnProperty p = aux_property(Vec(std::size_t(kCaseChunkRows) + 1, -1.0));
    test::check(!aux_accepts(p, kUnsafe), "the point is none of the many safe sets");
    // the first chunk tells whether the bounding takes the network
    const std::vector<int64_t> boxes{kCaseChunkRows, kCaseChunkRows, 1};
    for (const bool all : {true, false}) {
        Script s{{aux_takes(true)},
                 {aux_says("unsat"), aux_says(all ? "unsat" : "unknown")},
                 {aux_finds({})}};
        const NnVerifyResult r = aux_run(s, p, aux_options("bound-first", false));
        test::check(r.status == (all ? "unsat" : "unknown") && s.boxes == boxes,
                    "many cases: a proof needs every chunk");
    }
    // a chunk without a proof ends the search: its bounding refuses it, or leaves it open
    for (const bool takes : {false, true}) {
        Script s{{aux_takes(true), aux_takes(takes), aux_takes(true)},
                 {aux_says(takes ? "unknown" : "unsat"), aux_says("unsat")},
                 {aux_finds({})}};
        const NnVerifyResult r = aux_run(s, p, aux_options("bound-first", false));
        test::check(r.status == "unknown" && s.bounded == (takes ? 1U : 0U),
                    "many cases: no chunk after one without a proof");
    }
}

/// The inputs that verify refuses: no verdict at all.
void aux_check_inputs(const NnProperty &p) {
    const NnVerifyOptions o = aux_options("bound-first", false);
    // `says`: a part of verify's own message (a later step refuses some of them too)
    const auto refused = [&](const std::string &what, const NnProperty &q, double timeout,
                             const NeuralNetwork &nn, Error::Id id, const std::string &says = "") {
        bool raised = false;
        try {
            nn.verify(q, timeout, o);
        } catch (const Error &error) {
            raised = error.id() == id && std::string(error.what()).find(says) != std::string::npos;
        }
        test::check(raised, what + ": refused");
    };
    const NeuralNetwork nn = aux_network();
    // a script that would answer for each of them
    Script s{{aux_takes(true)}, {aux_says("unsat")}, {aux_finds({})}};
    aux_run(s, p, o);
    for (const Activation a : {Activation::softplus, Activation::root, Activation::inv_sqrt_root,
                               Activation::group_sort}) {
        refused("an activation without bounds", p, kTime, aux_network(a), Error::not_supported);
    }
    refused("a negative timeout", p, -1.0, nn, Error::wrong_value);
    refused("a timeout that is no number", p, std::nan(""), nn, Error::wrong_value);
    // each part of the property with another shape
    const std::vector<std::pair<std::string, std::function<void(NnProperty &)>>> changes{
        {"no box", [](NnProperty &q) { q.lo = q.hi = Tensor::zeros({0, 1}); }},
        {"other upper ends", [](NnProperty &q) { q.hi = Tensor::ones({2, 1}); }},
        {"another input dimension",
         [](NnProperty &q) {
             q.lo = Tensor::zeros({1, 2});
             q.hi = Tensor::ones({1, 2});
         }},
        {"another output dimension", [](NnProperty &q) { q.A = Tensor::ones({1, 1, 2}); }},
        {"other offsets", [](NnProperty &q) { q.b = Tensor::ones({1, 2}); }},
        {"offsets of two polytopes", [](NnProperty &q) { q.b = Tensor::ones({2, 1}); }},
        {"a polytope without a case", [](NnProperty &q) { q.poly_case.clear(); }},
    };
    for (const auto &[what, change] : changes) {
        NnProperty q = p;
        change(q);
        const bool box =
            what == "no box" || what == "other upper ends" || what == "another input dimension";
        refused(what, q, kTime, nn, Error::dimension_mismatch,
                box ? "the intervals must be" : "the polytopes must be");
    }
    // a polytope of a case that is not there
    for (const int64_t k : {-1, 1}) {
        NnProperty q = p;
        q.poly_case = {k};
        refused("the case " + std::to_string(k), q, kTime, nn, Error::wrong_value);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.isCounterexample")) {
        return 0;
    }
    oracle::run("neuralNetwork.isCounterexample", [](oracle::Random &) {
        if (oracle::pass() == "lean") {
            const NnProperty p = aux_property({0.5});
            test::check(aux_accepts(p, kUnsafe) && !aux_accepts(p, kSafe),
                        "one point is a counterexample, the other is none");
            aux_check_points(p);
            aux_check_errors(p);
            aux_check_other_errors(p);
            aux_check_refusals(p);
            aux_check_order(p);
            aux_check_proofs();
            aux_check_chunks();
            aux_check_many_cases();
            aux_check_inputs(p);
        }
    });
    return test::finish("verify's verdict from its strategies");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
