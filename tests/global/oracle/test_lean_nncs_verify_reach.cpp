// test_lean_nncs_verify_reach - NeurNetContrSys::verify's verdict against CORALean's verifyReach
//
// The oracle's neurNetContrSys.verifyReach and verifyReachPoly (verifyTreesFloat and
// verifyPolyTreesFloat) compute the reach of the loop, the checks of the specifications and the
// splits themselves from the initial set, the specifications and the cuts alone; CORA.cpp's verify
// agrees on the verdict verified, the pieces reached and the boxes of the verified leaves, bit for
// bit on lean: zonotopes and polynomial zonotopes, safe and unsafe sets, windows that are all
// times, an interval, an instant at the start or the end of a step or inside one, and splits by
// either rule. The times are powers of two, so that the steps and periods are exact. Falsification
// is no verdict of CORALean's and is not compared (test_lean_nncs_verify).

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       23-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/verify.m
// ORACLE: contDynamics/@neurNetContrSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/global/oracle/neur_net_contr_sys.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/neur_net_contr_sys/neur_net_contr_sys_fixture.h"
#include "dynamics/neur_net_contr_sys/private/priv_verify_trace.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kPeriod = 0.125;
constexpr double kStep = 0.03125;
constexpr double kHorizon = 0.5;

/// A specification x_d <= c or >= c on a window, as CORA.cpp's and the oracle's.
struct Bound {
    int64_t dim;
    double c;
    bool unsafe = false;
    std::optional<std::pair<double, double>> window = std::nullopt;
};

/// The plant's network in the oracle's layers.
std::vector<lean::NnLayer> aux_layers() {
    const cora::nn::NeuralNetwork nn = fixture::network();
    std::vector<lean::NnLayer> out;
    for (const auto &layer : nn.pairs().layers) {
        out.push_back(lean::NnLayer::linear(layer.W, layer.b));
        out.push_back(lean::NnLayer::tanh());
    }
    return out;
}

/// The options: the loop, the closed form.
ClosedLoopOptions aux_options() {
    ClosedLoopOptions o = fixture::options();
    o.plant.time_step = kStep;
    o.plant.error_bound = alg::ErrorBound::loop;
    return o;
}

/// CORA.cpp's specifications and the oracle's of the bounds.
std::pair<TimedSpecifications, std::vector<lean::ClosedLoopSpec>>
aux_specs(const std::vector<Bound> &bounds) {
    TimedSpecifications mine;
    std::vector<lean::ClosedLoopSpec> theirs;
    for (const Bound &b : bounds) {
        // the unsafe set x_d >= c is -x_d <= -c
        const double s = b.unsafe ? -1.0 : 1.0;
        const Tensor A = b.dim == 0 ? Tensor({{s, 0.0}}) : Tensor({{0.0, s}});
        const Tensor r = Tensor::from_data({s * b.c}, {1});
        const Polytope P(A, r);
        mine.push_back(
            {b.unsafe ? Specification::unsafe_set(P) : Specification::safe_set(P), b.window});
        theirs.push_back({A, r, b.unsafe ? "unsafeSet" : "safeSet", b.window});
    }
    return {std::move(mine), std::move(theirs)};
}

/// The sets of one verdict and another: the verdict verified, the pieces and the leaves.
void aux_same(const std::string &what, const ClosedLoopVerdict &mine,
              const lean::ClosedLoopReachVerdict &theirs) {
    // a falsified run is no theorem of CORALean's: its specification is not proven there either
    if (mine.verdict == Verdict::falsified) {
        test::check(!theirs.verified, what + ": falsified, not proven");
        return;
    }
    test::check((mine.verdict == Verdict::verified) == theirs.verified, what + ": the verdict");
    test::check(mine.pieces_reached == theirs.reached, what + ": the pieces reached");
    test::check(mine.verified_pieces.size() == theirs.leaves.size(), what + ": the leaves");
    for (std::size_t i = 0; i < mine.verified_pieces.size() && i < theirs.leaves.size(); ++i) {
        const std::string at = what + ": leaf " + std::to_string(i);
        test::check(oracle::agree(at, mine.verified_pieces[i].inf(), theirs.leaves[i].first) &&
                        oracle::agree(at, mine.verified_pieces[i].sup(), theirs.leaves[i].second),
                    at);
    }
}

/// The verdict of verify alone, without a split.
template <class Set>
Verdict aux_verdict(const Set &X0, const std::vector<Bound> &bounds) {
    const NeurNetContrSys sys(fixture::plant(), fixture::network(), kPeriod);
    Rng rng{uint64_t(2)};
    return sys.verify(X0, fixture::U(), kHorizon, aux_options(), aux_specs(bounds).first, 1, rng)
        .verdict;
}

/// verify on one thread, its cuts recorded, against the oracle's verifyReach; the verdict.
template <class Set>
Verdict aux_compare(const std::string &what, const Set &X0, const std::vector<Bound> &bounds,
                    VerifySplit split = {}) {
    const NeurNetContrSys sys(fixture::plant(), fixture::network(), kPeriod);
    const ClosedLoopOptions options = aux_options();
    split.max_threads = 1;
    const auto [specs, wire] = aux_specs(bounds);
    VerifyTrace trace;
    Rng rng{uint64_t(2)};
    priv_trace_verify(&trace);
    const ClosedLoopVerdict mine =
        sys.verify(X0, fixture::U(), kHorizon, options, specs, 1, rng, split);
    priv_trace_verify(nullptr);
    // the oracle's verdict from the initial set, the specifications and the cuts alone
    const lean::NeurNetContrSys loop(fixture::plant(), aux_layers(), 1, kPeriod);
    const int64_t depth = split.depth;
    std::optional<lean::ClosedLoopReachVerdict> theirs;
    if constexpr (std::is_same_v<Set, Zonotope>) {
        theirs = loop.verify(X0, fixture::U(), kHorizon, options.plant, wire, depth, trace.cuts);
    } else {
        theirs =
            loop.verify_poly(X0, fixture::U(), kHorizon, options.plant, wire, depth, trace.cuts);
    }
    aux_same(what, mine, *theirs);
    return mine.verdict;
}

/// The leaves in the order of their lower bounds, as threads reach them in any order.
template <class Leaf, class Lower>
std::vector<Leaf> aux_sorted(std::vector<Leaf> leaves, const Lower &lower) {
    std::sort(leaves.begin(), leaves.end(),
              [&](const Leaf &a, const Leaf &b) { return lower(a) < lower(b); });
    return leaves;
}

/// verify on three threads verifies the same leaves as the oracle.
template <class Set>
void aux_on_threads(const std::string &what, const Set &X0, const std::vector<Bound> &bounds,
                    VerifySplit split) {
    const NeurNetContrSys sys(fixture::plant(), fixture::network(), kPeriod);
    const ClosedLoopOptions options = aux_options();
    const auto [specs, wire] = aux_specs(bounds);
    // 1. one thread, its cuts recorded for the oracle
    split.max_threads = 1;
    VerifyTrace trace;
    Rng rng{uint64_t(2)};
    priv_trace_verify(&trace);
    const ClosedLoopVerdict one =
        sys.verify(X0, fixture::U(), kHorizon, options, specs, 1, rng, split);
    priv_trace_verify(nullptr);
    test::check(one.verdict == Verdict::verified, what + ": verified");
    // 2. three threads
    split.max_threads = 3;
    Rng again{uint64_t(2)};
    ClosedLoopVerdict mine =
        sys.verify(X0, fixture::U(), kHorizon, options, specs, 1, again, split);
    // 3. the oracle with the cuts of the first run
    const lean::NeurNetContrSys loop(fixture::plant(), aux_layers(), 1, kPeriod);
    lean::ClosedLoopReachVerdict theirs;
    if constexpr (std::is_same_v<Set, Zonotope>) {
        theirs =
            loop.verify(X0, fixture::U(), kHorizon, options.plant, wire, split.depth, trace.cuts);
    } else {
        theirs = loop.verify_poly(X0, fixture::U(), kHorizon, options.plant, wire, split.depth,
                                  trace.cuts);
    }
    // 4. the same leaves, both sorted
    mine.verified_pieces = aux_sorted(std::move(mine.verified_pieces),
                                      [](const Interval &I) { return I.inf().data(); });
    theirs.leaves =
        aux_sorted(std::move(theirs.leaves), [](const auto &leaf) { return leaf.first.data(); });
    aux_same(what, mine, theirs);
}

/// Bounds at one instant, a time of the grid, that the set there keeps and the set one step before
/// (at the start: after) does not, or the reverse: the set at the instant alone decides.
template <class Set>
void aux_instants(const std::string &kind, const Set &X0) {
    const NeurNetContrSys sys(fixture::plant(), fixture::network(), kPeriod);
    const auto R = sys.reach(X0, fixture::U(), kHorizon, aux_options());
    // the largest value of x_d over the set at the time j kStep
    const auto top = [&](std::size_t j, std::size_t d) {
        return R.time_point[j].interval().sup().data()[d];
    };
    const std::size_t last = R.time_point.size() - 1;
    test::check(last == std::size_t(kHorizon / kStep), kind + ": the times of the grid");
    bool falls = false, rises = false;
    for (const std::size_t d : {0, 1}) {
        // the start, the end of the first step, of the first period and of the horizon
        for (const std::size_t j : {std::size_t(0), std::size_t(1), std::size_t(4), last}) {
            const double here = top(j, d), other = top(j == 0 ? 1 : j - 1, d),
                         at = double(j) * kStep;
            // half way to a larger value, just below a value that is larger itself
            const double c = here + (here < other ? 0.5 : 0x1p-6) * (other - here);
            const std::string what =
                "x" + std::to_string(d + 1) + " at " + std::to_string(at) + " " + kind;
            const Verdict v = aux_compare(what, X0, {{int64_t(d), c, false, std::pair{at, at}}});
            test::check((v == Verdict::verified) == (here < other), what + ": this set decides");
            falls = falls || (j > 0 && here < other);
            rises = rises || (j > 0 && here > other && v == Verdict::unknown);
        }
    }
    test::check(falls && rises, kind + ": a bound that begins to hold and one that ends");
}

/// The bounds on one kind of initial set: that hold or not, with windows and splits.
template <class Set>
void aux_cases(const std::string &kind, const Set &X0) {
    const auto compare = [&](const std::string &what, const std::vector<Bound> &bounds,
                             VerifySplit split = {}) {
        return aux_compare(what + " " + kind, X0, bounds, split);
    };
    // one bound that holds, one that the first steps refuse, an unsafe set far away
    compare("x1 <= 10", {{0, 10.0}});
    compare("x1 <= 1", {{0, 1.0}});
    compare("unsafe x2 >= 9", {{1, 9.0, true}});
    // the windows: an interval, instants at a step's end and inside one, one past the horizon
    compare("x2 <= 2.3 late", {{1, 2.3, false, std::pair{0.25, 0.5}}});
    compare("x2 <= 2.3 at the end", {{1, 2.3, false, std::pair{0.5, 0.5}}});
    compare("x2 <= 2.3 at a step", {{1, 2.3, false, std::pair{0.25, 0.25}}});
    compare("x2 <= 2.3 inside a step", {{1, 2.3, false, std::pair{0.26, 0.26}}});
    compare("x2 <= 10 beyond", {{1, 10.0, false, std::pair{0.75, 1.0}}});
    compare("two bounds", {{0, 10.0}, {1, 10.0, false, std::pair{0.0, 0.0}}});
    // two bounds of x2 that only a split shows, searched with verify alone
    int split_seen = 0;
    bool threaded = false;
    for (double c = 2.45; c > 2.2 && split_seen < 2; c -= 0.005) {
        const std::vector<Bound> bounds{{1, c}};
        const std::string at = "x2 <= " + std::to_string(c);
        if (aux_verdict(X0, bounds) != Verdict::unknown) {
            continue;
        }
        ++split_seen;
        compare(at + " whole", bounds);
        for (const VerifySplit::Rule rule :
             {VerifySplit::Rule::sensitivity, VerifySplit::Rule::widest}) {
            const std::string r = rule == VerifySplit::Rule::widest ? " widest" : " sens";
            if (compare(at + r + " depth 4", bounds, {.depth = 4, .rule = rule}) ==
                    Verdict::verified &&
                !threaded) {
                aux_on_threads(at + " threads " + kind, X0, bounds, {.depth = 4, .rule = rule});
                threaded = true;
            }
        }
    }
    test::check(split_seen == 2, kind + ": two bounds that only a split can show");
    test::check(threaded, kind + ": a split that verified on threads");
    aux_instants(kind, X0);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neurNetContrSys.verifyReach", [&](oracle::Random &) {
        if (oracle::pass() == "lean") {
            aux_cases("zonotope", fixture::X0());
        }
    });
    oracle::run("neurNetContrSys.verifyReachPoly", [&](oracle::Random &) {
        if (oracle::pass() == "lean") {
            aux_cases("polynomial", PolyZonotope(fixture::X0()));
        }
    });
    return test::finish("NeurNetContrSys verify by the reach against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
