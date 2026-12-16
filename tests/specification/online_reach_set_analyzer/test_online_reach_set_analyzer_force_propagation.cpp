// test_online_reach_set_analyzer_force_propagation - a propagation of an online analyzer on demand

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m:forcePropagation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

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

/// A forced propagation decides before the frequency is reached and makes the tentative final.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    OnlineReachSetAnalyzer f((x[0] < 6.0).finally(StlInterval(0, 1)), 3);
    f.observe_set(box(5, 11), step(0, 1), 0);
    f.force_propagation();
    check(f.get_verdict() == FourValued::true_, b + ": a forced propagation");
    // a tentative observation, never propagated (frequency 0), made final
    const Stl q =
        Stl::proposition("q", AtomicProposition(Interval(test::vec({0, 0}), test::vec({1, 1}))));
    OnlineReachSetAnalyzer h(q, 0);
    h.observe_set(Interval(test::vec({0.2, 0.2}), test::vec({0.5, 0.5})), StlInterval(0, 1), 0,
                  StlInterval(0, 1));
    check(h.get_verdict() == FourValued::inconclusive, b + ": tentative, never propagated");
    h.force_propagation();
    check(h.get_verdict() == FourValued::true_, b + ": made final");
    ChecksScope off(false);
    h.force_propagation();
    check(h.get_verdict() == FourValued::true_, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_reach_set_analyzer_force_propagation");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
