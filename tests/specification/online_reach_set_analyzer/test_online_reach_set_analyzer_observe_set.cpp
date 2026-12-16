// test_online_reach_set_analyzer_observe_set - observations of sets and the formula graph

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m:onlineReachSetAnalyzer
// CORA: specification/onlineReachSetAnalyzer.m:observeSet

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::specification;
using cora::sets::Interval;
using cora::sets::Zonotope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's square of radius 0.25 around (c1, c2).
Zonotope box(double c1, double c2) { return Zonotope(test::vec({c1, c2}), Tensor::eye(2) * 0.25); }

/// [a, b), the interval of one observation.
StlInterval step(double a, double b) { return {a, b, true, false}; }

/// CORA's cases: finally propagated every three observations, and until every observation.
void cora_cases(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl ap1 = x[0] < 6.0, ap2 = x[1] > 10.0;
    OnlineReachSetAnalyzer a(ap1.finally(StlInterval(0, 1)), 3);
    a.observe_set(box(5, 11), step(0, 1), 0);
    check(a.get_verdict() == FourValued::inconclusive, b + ": not propagated yet");
    a.observe_set(box(7, 9), step(1, 2), 0);
    check(a.get_verdict() == FourValued::inconclusive, b + ": still not propagated");
    a.observe_set(box(6, 10), step(2, 3), 0);
    check(a.get_verdict() == FourValued::true_, b + ": the third observation propagates");
    check(a.num_observations() == 3 && a.propagation_frequency() == 3, b + ": the counter");
    // ap1 U[0, inf) G(0, 2) ap2
    const double inf = std::numeric_limits<double>::infinity();
    OnlineReachSetAnalyzer u(
        ap1.until(ap2.globally(StlInterval(0, 2, false)), StlInterval(0, inf)));
    const FourValued expected[] = {FourValued::inconclusive, FourValued::inconclusive,
                                   FourValued::inconclusive, FourValued::true_};
    const Zonotope sets[] = {box(5, 11), box(5, 10), box(7, 11), box(6, 11)};
    for (int k = 0; k < 4; ++k) {
        u.observe_set(sets[k], step(k, k + 1.0), 0);
        check(u.get_verdict() == expected[k], b + ": until, step " + std::to_string(k));
    }
}

/// The graph: shared subformulas, leaves, propositions; an empty interval; invalid inputs.
void graph(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl p = x[0] < 6.0;
    // p & F p: p is one node with two parents (the & and the until of F)
    const OnlineReachSetAnalyzer g(p & p.finally(StlInterval(0, 1)));
    check(g.nodes().size() == 4 && g.nodes()[0].type() == OnlineNodeType::and_,
          b + ": the root and three more nodes");
    check(g.leaves().size() == 2 && g.nodes()[1].parents().size() == 2, b + ": p is shared");
    // a named proposition is a leaf of its own; an empty interval is no observation
    const Stl q =
        Stl::proposition("q", AtomicProposition(Interval(test::vec({0, 0}), test::vec({1, 1}))));
    OnlineReachSetAnalyzer h(q, 0);
    h.observe_set(Interval(test::vec({0.2, 0.2}), test::vec({0.5, 0.5})), StlInterval(), 0);
    check(h.num_observations() == 0, b + ": an empty interval is no observation");
    // invalid inputs
    check(test::raises([&] { OnlineReachSetAnalyzer(p, -1); }, Error::wrong_input_in_constructor),
          b + ": a negative frequency");
    check(test::raises([&] { h.observe_set(box(0, 0), step(0, 1), -1); }, Error::wrong_value),
          b + ": a negative location");
    ChecksScope off(false);
    OnlineReachSetAnalyzer c(p);
    c.observe_set(box(5, 9), StlInterval(0, 1), 0);
    check(c.get_verdict() == FourValued::true_, b + ": checks off");
}

/// All cases on one backend.
void run(const std::string &b) {
    cora_cases(b);
    graph(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_reach_set_analyzer_observe_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
