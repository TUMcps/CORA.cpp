// test_reach_set_analyzer_analyze - the signals of every path of a tree of reachable sets

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:analyze

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/set.h"
#include "cora/specification/kleene.h"
#include "cora/specification/reach_set_analyzer.h"
#include "reach_set_analyzer_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using rsa_test::halfspace;
using rsa_test::is;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const Kleene T = Kleene::true_, U = Kleene::unknown, F = Kleene::false_;


/// The paths of a tree: the root, then two children; each path from a copy of the analyzer.
void run(const std::string &b) {
    using rsa_test::branch;
    const ReachSetAnalyzer a({{"p", halfspace(0, 1, 3)}}, 3);
    const std::vector<dynamics::ReachSet<sets::Set>> R = {branch({0}, 0, -1), branch({0, 0}, 1, 0),
                                                          branch({5, 5}, 1, 0)};
    const std::vector<KleeneSignals> paths = a.analyze(R);
    check(paths.size() == 2, b + ": one path per leaf");
    check(is(paths[0].at("p"), {3}, {T}), b + ": the first child stays below");
    check(is(paths[1].at("p"), {1, 3}, {T, F}), b + ": the second child is above");
    check(is(a.signals().at("p"), {3}, {U}), b + ": the analyzer is not changed");
    // a parent that is no earlier branch is refused
    const std::vector<dynamics::ReachSet<sets::Set>> bad = {branch({0}, 0, 1), branch({0}, 1, 0)};
    check(test::raises([&] { (void)a.analyze(bad); }, Error::wrong_value), b + ": a cycle");
    ChecksScope off(false);
    check(a.analyze(R).size() == 2, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_reach_set_analyzer_analyze");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
