// test_online_reach_set_analyzer_get_verdict - the verdict of an online analyzer at time 0

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m:getVerdict

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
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

/// CORA's atomic proposition: true, unknown and false sets at time 0.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Zonotope cases[] = {box(5, 9), box(6, 9), box(7, 10)};
    const FourValued values[] = {FourValued::true_, FourValued::unknown, FourValued::false_};
    for (int k = 0; k < 3; ++k) {
        OnlineReachSetAnalyzer p(x[0] < 6.0);
        p.observe_set(cases[k], StlInterval(0, 1), 0);
        check(p.get_verdict() == values[k], b + ": the proposition, case " + std::to_string(k));
    }
    // nothing observed is inconclusive
    check(OnlineReachSetAnalyzer(x[0] < 6.0).get_verdict() == FourValued::inconclusive,
          b + ": nothing observed");
    ChecksScope off(false);
    check(OnlineReachSetAnalyzer(Stl(true)).get_verdict() == FourValued::true_, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_reach_set_analyzer_get_verdict");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
