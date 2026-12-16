// test_reach_set_analyzer_analyze_time_interval - the marks of one set over a time interval

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:reachSetAnalyzer
// CORA: specification/reachSetAnalyzer.m:analyzeTimeInterval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/reach_set_analyzer.h"
#include "cora/specification/stl_interval.h"
#include "reach_set_analyzer_testing.h"
#include "testing.h"

#include <map>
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


/// CORA's test: nine squares moving up, each over two time units.
void cora_case(const std::string &b) {
    ReachSetAnalyzer a({{"p1", halfspace(0, 1, 3)}, {"p2", halfspace(1, 1, 5)}}, 10);
    for (int k = 0; k < 9; ++k) {
        a.analyze_time_interval(square(0.5 * k), 0, StlInterval(k, k + 2.0));
    }
    const KleeneSignals s = a.signals();
    check(is(s.at("p1"), {5, 8, 10}, {T, U, F}), b + ": CORA's p1");
    check(is(s.at("p2"), {4, 7, 10}, {T, U, F}), b + ": CORA's p2");
    check(a.aps().size() == 2 && a.masks().empty(), b + ": the propositions and no mask");
}

/// A mask lets a proposition be marked only where it is true somewhere in the interval.
void masked(const std::string &b) {
    std::map<std::string, FiniteSignal<bool>> m{
        {"p", FiniteSignal<bool>::indicator(4, StlInterval(0, 1))}};
    ReachSetAnalyzer a({{"p", halfspace(0, 1, 3)}}, 4, m);
    a.analyze_time_interval(square(0), 0, StlInterval(0, 2));
    a.analyze_time_interval(square(5), 0, StlInterval(2, 4));
    check(is(a.signals().at("p"), {2, 4}, {T, U}), b + ": the second set is masked");
}

/// The invalid inputs, and the checks off.
void invalid(const std::string &b) {
    check(test::raises([] { ReachSetAnalyzer({{"p", halfspace(0, 1, 3)}}, -1); },
                       Error::wrong_input_in_constructor),
          b + ": a negative duration");
    check(test::raises(
              [] {
                  ReachSetAnalyzer({{"p", halfspace(0, 1, 3)}}, 1,
                                   {{"q", FiniteSignal<bool>({1}, {true})}});
              },
              Error::wrong_input_in_constructor),
          b + ": a mask of no proposition");
    ReachSetAnalyzer a({{"p", halfspace(0, 1, 3)}}, 4);
    check(test::raises([&] { a.analyze_time_interval(square(0), 0, StlInterval(1.0)); },
                       Error::wrong_value),
          b + ": a point interval");
    ChecksScope off(false);
    a.analyze_time_interval(square(0), 0, StlInterval(0, 4));
    check(is(a.signals().at("p"), {4}, {T}), b + ": checks off");
}

/// All cases on one backend.
void run(const std::string &b) {
    cora_case(b);
    masked(b);
    invalid(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_reach_set_analyzer_analyze_time_interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
