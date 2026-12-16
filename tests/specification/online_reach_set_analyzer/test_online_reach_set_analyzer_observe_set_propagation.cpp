// test_online_reach_set_analyzer_observe_set_propagation - observations propagated up the graph

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's private methods propagate and propagateRec, through the public ones

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using cora::sets::Zonotope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's square of radius 0.25 around (c1, c2).
Zonotope box(double c1, double c2) { return Zonotope(test::vec({c1, c2}), Tensor::eye(2) * 0.25); }

/// The private propagate, through the observations that trigger it (frequency 1) and on demand.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl phi = (x[0] < 6.0).finally(StlInterval(0, 1)) & (x[1] > 0.0);
    const StlInterval first(0, 1, true, false);
    // never propagated (frequency 0): undecided until a propagation
    OnlineReachSetAnalyzer a(phi, 0);
    a.observe_set(box(5, 11), first, 0);
    check(a.get_verdict() == FourValued::inconclusive, b + ": not propagated yet");
    a.force_propagation();
    check(a.get_verdict() == FourValued::true_, b + ": propagated to the root");
    // every observation propagates (frequency 1)
    OnlineReachSetAnalyzer e(phi, 1);
    e.observe_set(box(5, 11), first, 0);
    check(e.get_verdict() == FourValued::true_, b + ": propagated on observation");
    // a tentative observation: final where its propagation makes it valid, else undecided
    OnlineReachSetAnalyzer t(phi, 1);
    t.observe_set(box(5, 11), first, 0, StlInterval(0, 1));
    check(t.get_verdict() == FourValued::true_, b + ": tentative, made valid");
    OnlineReachSetAnalyzer u(phi, 1);
    u.observe_set(box(5, 11), first, 0, StlInterval());
    check(u.get_verdict() == FourValued::inconclusive, b + ": tentative, not made valid");
    // a violated conjunct decides false
    OnlineReachSetAnalyzer f(phi, 1);
    f.observe_set(box(5, -11), first, 0);
    check(f.get_verdict() == FourValued::false_, b + ": a violated conjunct");
    ChecksScope off(false);
    OnlineReachSetAnalyzer g(phi, 1);
    g.observe_set(box(5, 11), first, 0);
    check(g.get_verdict() == FourValued::true_, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_reach_set_analyzer_observe_set_propagation");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
