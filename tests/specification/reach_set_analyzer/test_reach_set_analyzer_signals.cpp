// test_reach_set_analyzer_signals - the Kleene signals the marks of an analyzer give

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:signals

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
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


/// Nothing marked is unknown; a set inside and one outside give true and false.
void run(const std::string &b) {
    const ReachSetAnalyzer empty({{"p", halfspace(0, 1, 3)}}, 2);
    check(is(empty.signals().at("p"), {2}, {U}), b + ": nothing marked");
    ReachSetAnalyzer a({{"p", halfspace(0, 1, 3)}}, 4);
    a.analyze_time_interval(square(0), 0, StlInterval(0, 2));
    a.analyze_time_interval(square(5), 0, StlInterval(2, 4));
    check(is(a.signals().at("p"), {2, 4}, {T, F}), b + ": true, then false");
    ChecksScope off(false);
    check(a.signals().size() == 1, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_reach_set_analyzer_signals");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
