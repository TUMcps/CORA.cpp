// test_reach_set_analyzer_analyze_single - the marks of one reachable set, step by step

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:analyzeSingle

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/reach_set_analyzer.h"
#include "cora/specification/stl_interval.h"
#include "reach_set_analyzer_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using rsa_test::halfspace;
using rsa_test::is;
using rsa_test::square;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const Kleene T = Kleene::true_, U = Kleene::unknown, F = Kleene::false_;


/// A uniform reachable set of zonotopes: the times are the steps.
dynamics::ReachSet<sets::Zonotope> uniform() {
    dynamics::ReachSet<sets::Zonotope> R;
    R.time_step = 0.5;
    for (int k = 0; k < 4; ++k) {
        R.time_interval.emplace_back(test::vec({0.0, k * 1.0}), Tensor::eye(2) * 0.1);
    }
    return R;
}

/// The steps of a uniform set, one branch through analyze, a step of 0, the checks off.
void run(const std::string &b) {
    const dynamics::ReachSet<sets::Zonotope> R = uniform();
    ReachSetAnalyzer a({{"p", halfspace(0, 1, 1.5)}}, 2);
    a.analyze_single(R);
    check(is(a.signals().at("p"), {1, 2}, {T, F}), b + ": the steps of 0.5");
    ReachSetAnalyzer c({{"p", halfspace(0, 1, 1.5)}}, 2);
    check(is(c.analyze(std::vector<dynamics::ReachSet<sets::Zonotope>>{R})[0].at("p"), {1, 2},
             {T, F}),
          b + ": one branch");
    // a step of 0 gives point intervals, which are refused
    dynamics::ReachSet<sets::Zonotope> flat = R;
    flat.time_step = 0;
    ReachSetAnalyzer d({{"p", halfspace(0, 1, 1.5)}}, 2);
    check(test::raises([&] { d.analyze_single(flat); }, Error::wrong_value), b + ": a step of 0");
    ChecksScope off(false);
    ReachSetAnalyzer e({{"p", halfspace(0, 1, 1.5)}}, 2);
    e.analyze_single(R);
    check(is(e.signals().at("p"), {1, 2}, {T, F}), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_reach_set_analyzer_analyze_single");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
