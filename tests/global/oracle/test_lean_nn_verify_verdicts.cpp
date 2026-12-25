// test_lean_nn_verify_verdicts - verify's verdict from the answers of its steps, against CORALean
//
// An attack and a bounding of the caller answer from a random script: a point (a counterexample,
// one of the box's ends rounded to binary32, one beside the boxes), a proof, nothing, a refusal or
// an error. neuralNetwork.combineVerdicts gets the same answers in the order of verify's steps
// (root check, attack, branch and bound or the chunks of the oracle's neuralNetwork.verifyCases,
// attack), a refusal and an error as "unknown"; the verdict and the point of "sat" are the same bit
// for bit. The loop over the chunks also runs alone, on lists without some or all of the cases. The
// proofs of the script are often wrong: what a step answers is not checked here.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/verify.m
// ORACLE: coracpp/neuralNetwork/verify_case_chunks

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn_graph_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;


// The script --------------------------------------------------------------------------------------

/// What one step answers: "sat" with a point, "unsat", "unknown", "refuse" (its bounding does not
/// take the network) or "raise".
struct Answer {
    std::string kind;
    Vec x = {};
};

/// The answers of the bounding's and of the attack's calls in their order.
struct Script {
    /// What the bounding says when verify asks first: "takes" the network, "refuse" or "raise".
    std::string first = "takes";
    /// The answers of the bounding's calls.
    std::vector<Answer> bounds;
    /// The answers of the attack's calls.
    std::vector<Answer> attacks;
    /// The calls so far.
    std::size_t prepared = 0, bounded = 0, attacked = 0;
};

/// One of the errors that leave a step open, in turn.
void aux_raise(std::size_t n) {
    if (n % 3 == 0) {
        throw std::bad_alloc();
    }
    if (n % 3 == 1) {
        throw Error(Error::out_of_float_range, "a bound beyond the range");
    }
    check_deadline(-std::numeric_limits<double>::infinity());
}

/// The bounding of a script.
struct Scripted : Bounding {
    explicit Scripted(Script &of) : script(of) {}
    bool prepare(NnProblem &) override {
        if (script.prepared++ == 0) {
            // out of memory or beyond the float range: as if it did not take the network
            if (script.first == "raise") {
                aux_raise(script.attacks.size() % 2);
            }
            return script.first == "takes";
        }
        // the bounding of the root check or of a chunk: a refusal is its answer
        if (script.bounds.at(script.bounded).kind == "refuse") {
            ++script.bounded;
            return false;
        }
        return true;
    }
    std::string branch_and_bound(NnProblem &, double, std::map<std::string, double> &,
                                 AttackResult &found) override {
        const Answer &a = script.bounds.at(script.bounded++);
        found.x = a.x;
        if (a.kind == "raise") {
            aux_raise(script.bounded);
        }
        return a.kind == "refuse" ? "unknown" : a.kind;
    }
    Script &script;
};

/// The attack of a script.
struct ScriptedAttack : Attack {
    explicit ScriptedAttack(Script &of) : script(of) {}
    AttackResult run(NnProblem &, double, int64_t) override {
        const Answer &a = script.attacks.at(script.attacked++);
        // an attack has no bounds beyond the float range
        if (a.kind == "raise") {
            aux_raise(script.attacked % 2 == 0 ? 0 : 2);
        }
        AttackResult r;
        r.x = a.x;
        return r;
    }
    Script &script;
};

/// The answer as the oracle gets it: a step without a point or a proof is "unknown".
lean::NnAnswer aux_sent(const Answer &a) {
    if (a.kind == "sat") {
        return {"sat", Tensor::from_data(a.x, {int64_t(a.x.size())})};
    }
    return {a.kind == "unsat" ? "unsat" : "unknown"};
}


// The property ------------------------------------------------------------------------------------

/// A property and points to answer: per case one point of its box.
struct Case {
    NnProperty p;
    std::vector<Vec> points;
};

/// C boxes with a polytope of K rows each; about every second one holds the output of its point,
/// the others are out of reach.
Case aux_case(oracle::Random &rnd, const NeuralNetwork &nn, int64_t C, int64_t n, int64_t m,
              int64_t K) {
    Case out;
    NnProperty &p = out.p;
    p.lo = rnd.matrix(C, n) * 0.4;
    p.hi = p.lo + rnd.matrix(C, n).abs() * 0.5;
    p.A = rnd.matrix(C * K, m).reshape({C, K, m});
    const Vec lo = p.lo.data(), hi = p.hi.data(), A = p.A.data();
    Vec b;
    for (int64_t c = 0; c < C; ++c) {
        // 1. a point of the box, sometimes its corner, whose rounding may lie outside
        const double t = rnd.uniform(0, 1) < 0.4 ? 1.0 : rnd.uniform(0, 1);
        Vec x;
        for (int64_t i = 0; i < n; ++i) {
            const auto at = std::size_t(c * n + i);
            x.push_back(t < 1.0 ? lo[at] + t * (hi[at] - lo[at]) : hi[at]);
        }
        // 2. the offsets of its polytope around its output
        const Vec y = nn.evaluate(Tensor::from_data(x, {1, n})).data();
        const double gap = rnd.uniform(0, 1) < 0.5 ? 0.01 : -50.0;
        for (int64_t k = 0; k < K; ++k) {
            double at = gap;
            for (int64_t j = 0; j < m; ++j) {
                at += A[std::size_t((c * K + k) * m + j)] * y[std::size_t(j)];
            }
            b.push_back(at);
        }
        out.points.push_back(x);
        p.poly_case.push_back(c);
    }
    p.b = Tensor::from_data(b, {C, K});
    return out;
}

/// A random answer; an attack has no proof and refuses nothing.
Answer aux_answer(oracle::Random &rnd, const Case &c, bool attack, double proof) {
    const double u = rnd.uniform(0, 1);
    if (!attack && u < proof) {
        return {"unsat"};
    }
    if (u > 0.9) {
        return {"raise"};
    }
    if (u > 0.8 && !attack) {
        return {"refuse"};
    }
    if (u > 0.6) {
        return {"unknown"};
    }
    // a point of a case: as it is, its next binary32 number, or beside the box
    const auto k = std::size_t(rnd.uniform(0, double(c.points.size()) - 1e-9));
    Vec x = c.points[k];
    const double way = rnd.uniform(0, 1);
    for (double &v : x) {
        v = way < 0.4 ? v : way < 0.7 ? double(float(v)) : v + 3.0;
    }
    return {"sat", x};
}


// The checks --------------------------------------------------------------------------------------

/// verify and the oracle on the same answers; counts the verdicts.
void aux_check(oracle::Random &rnd, int64_t C, int64_t K, double proof, const std::string &what,
               std::map<std::string, int> &seen) {
    const int64_t n = 2, m = 2;
    const NeuralNetwork nn(
        {{rnd.matrix(4, n), rnd.point(4) * 0.3}, ReLU(), {rnd.matrix(m, 4), rnd.point(m) * 0.3}});
    const Case c = aux_case(rnd, nn, C, n, m, K);
    // 1. the options, and the chunks that the oracle makes of the cases
    NnVerifyOptions o;
    o.bounding_method = o.falsification_method = "from-script";
    o.falsification_order = rnd.uniform(0, 1) < 0.5 ? "attack-first" : "bound-first";
    o.root_check_first = rnd.uniform(0, 1) < 0.5;
    const bool attack_first = o.falsification_order == "attack-first";
    const std::vector<std::vector<int64_t>> chunks =
        lean::verify_cases(c.p.lo, c.p.hi, K, c.p.poly_case, kCaseChunkRows).chunks;
    const bool chunked = chunks.size() > 1;
    // 2. the script, and the same answers in the order of the steps
    Script s;
    const double ask = rnd.uniform(0, 1);
    s.first = ask < 0.8 ? "takes" : ask < 0.9 ? "refuse" : "raise";
    const bool takes = s.first == "takes";
    std::vector<lean::NnStep> steps;
    const auto bound = [&] {
        s.bounds.push_back(aux_answer(rnd, c, false, proof));
        return aux_sent(s.bounds.back());
    };
    const auto attack = [&] {
        s.attacks.push_back(aux_answer(rnd, c, true, 0.0));
        steps.push_back({aux_sent(s.attacks.back())});
    };
    // the root check, the attack before the bounding, the bounding or its chunks, the last attack
    if (attack_first && o.root_check_first && takes && !chunked) {
        steps.push_back({bound()});
    }
    if (attack_first) {
        attack();
    }
    if (takes) {
        lean::NnStep step;
        step.chunked = chunked;
        if (chunked) {
            for (const std::vector<int64_t> &held : chunks) {
                step.chunks.emplace_back(held, bound());
            }
        } else {
            step.answer = bound();
        }
        steps.push_back(step);
    } else {
        // a bounding that does not take the network is not asked: its proof counts for nothing
        s.bounds.push_back({"unsat"});
    }
    attack();
    // 3. both verdicts
    register_bounding("from-script",
                      [&](const NnVerifyOptions &) { return std::make_unique<Scripted>(s); });
    register_attack("from-script",
                    [&](const NnVerifyOptions &) { return std::make_unique<ScriptedAttack>(s); });
    const NnVerifyResult mine = nn.verify(c.p, 100.0, o);
    const lean::NnAnswer theirs = lean::combine_verdicts(
        aux_graph(nn, std::vector<bool>(nn.pairs().layers.size(), false)), steps, c.p.lo, c.p.hi,
        c.p.A.reshape({C * K, m}), c.p.b.reshape({C * K, 1}), K, c.p.poly_case);
    test::check(mine.status == theirs.status, what + ": the verdict is " + theirs.status +
                                                  " by the oracle, " + mine.status + " by verify");
    if (mine.status == "sat" && theirs.status == "sat") {
        test::check(mine.x == theirs.x.data(), what + ": the point that was checked");
    }
    ++seen[theirs.status];
}

/// The loop over the chunks alone, on lists that verify never makes: without some cases, or empty.
/// The scripts hold no points, as the loop leaves their check to verify.
void aux_check_lists(oracle::Random &rnd, std::map<std::string, int> &seen) {
    const int64_t n = 2, m = 2, C = 4, K = kCaseChunkRows / 2;
    const NeuralNetwork nn(
        {{rnd.matrix(4, n), rnd.point(4) * 0.3}, ReLU(), {rnd.matrix(m, 4), rnd.point(m) * 0.3}});
    const Case c = aux_case(rnd, nn, C, n, m, K);
    // 1. each case in a chunk of its own or in the last one, or left out
    std::vector<std::vector<int64_t>> chunks;
    const double leave = rnd.uniform(0, 1) < 0.5 ? 0.0 : rnd.uniform(0, 1) < 0.5 ? 0.3 : 1.0;
    for (int64_t k = 0; k < C; ++k) {
        if (rnd.uniform(0, 1) < leave) {
            continue;
        }
        if (chunks.empty() || rnd.uniform(0, 1) < 0.5) {
            chunks.emplace_back();
        }
        chunks.back().push_back(k);
    }
    // 2. the answers, mostly proofs
    Script s;
    s.prepared = 1;
    lean::NnStep step;
    step.chunked = true;
    for (const std::vector<int64_t> &held : chunks) {
        const double u = rnd.uniform(0, 1);
        s.bounds.push_back({u < 0.9 ? "unsat" : u < 0.95 ? "unknown" : "refuse"});
        step.chunks.emplace_back(held, aux_sent(s.bounds.back()));
    }
    // 3. both verdicts
    register_bounding("from-script",
                      [&](const NnVerifyOptions &) { return std::make_unique<Scripted>(s); });
    NnVerifyOptions o;
    o.bounding_method = "from-script";
    NnProblem problem(nn, c.p, o, {});
    std::map<std::string, double> stats;
    AttackResult found;
    const std::string mine =
        priv_verify_chunks(problem, chunks, std::numeric_limits<double>::infinity(), stats, found);
    const lean::NnAnswer theirs = lean::combine_verdicts(
        aux_graph(nn, std::vector<bool>(nn.pairs().layers.size(), false)), {step}, c.p.lo, c.p.hi,
        c.p.A.reshape({C * K, m}), c.p.b.reshape({C * K, 1}), K, c.p.poly_case);
    test::check(mine == theirs.status, "a list of " + std::to_string(chunks.size()) +
                                           " chunks: the verdict is " + theirs.status +
                                           " by the oracle, " + mine + " by the loop");
    seen[theirs.status] += 1;
    seen["empty"] += chunks.empty() ? 1 : 0;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.combineVerdicts")) {
        return 0;
    }
    oracle::run("neuralNetwork.combineVerdicts", [](oracle::Random &rnd) {
        std::map<std::string, int> whole, parts;
        // a few cases at once, then more rows than one chunk holds
        for (int trial = 0; trial < 300; ++trial) {
            aux_check(rnd, 1 + trial % 3, 1 + trial % 2, 0.15, "steps", whole);
        }
        for (int trial = 0; trial < 60; ++trial) {
            aux_check(rnd, 3 + trial % 3, kCaseChunkRows / 2, 0.7, "chunks", parts);
        }
        std::map<std::string, int> lists;
        for (int trial = 0; trial < 60; ++trial) {
            aux_check_lists(rnd, lists);
        }
        test::check(lists["unsat"] > 5 && lists["unknown"] > 5 && lists["empty"] > 2,
                    "lists of chunks with a proof, without one and without a chunk occur");
        for (const char *status : {"sat", "unsat", "unknown"}) {
            test::check(whole[status] > 10 && parts[status] > 3,
                        std::string("the verdict ") + status + " occurs");
        }
    });
    return test::finish("verify's verdict against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
