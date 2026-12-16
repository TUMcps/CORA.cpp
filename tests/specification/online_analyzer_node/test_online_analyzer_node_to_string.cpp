// test_online_analyzer_node_to_string - the label of a node of the formula graph

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:toStr
// PROPERTY: specification/onlineAnalyzerNode.m:toStr

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/stl_interval.h"
#include "online_analyzer_node_testing.h"
#include "testing.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using namespace node_test;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Property: the label of an until is "until" and its random window, of the others their symbol.
void random_labels(const std::string &b) {
    Rng rng(89);
    bool fine = true;
    for (int trial = 0; trial < 40; ++trial) {
        // an until over a random window
        const std::vector<double> u = rng.uniform(2, 0.0, 4.0);
        const StlInterval w(std::min(u[0], u[1]), std::max(u[0], u[1]));
        const OnlineAnalyzerNode n(OnlineNodeType::until, trial, {-1}, true, std::nullopt, w);
        fine = fine && n.to_string() == "until " + w.to_string();
    }
    // the symbols of the other types
    fine = fine && OnlineAnalyzerNode(OnlineNodeType::or_, 3, {-1}).to_string() == "|" &&
           OnlineAnalyzerNode(OnlineNodeType::true_, 1, {-1}).to_string() == "true" &&
           OnlineAnalyzerNode(OnlineNodeType::false_, 2, {-1}).to_string() == "false";
    check(fine, b + ": the label of every type");
}

/// The label of each type.
void run(const std::string &b) {
    random_labels(b);
    const OnlineAnalyzerNode u(OnlineNodeType::until, 0, {-1}, true, std::nullopt,
                               StlInterval(0, 2));
    check(u.to_string() == "until " + StlInterval(0, 2).to_string(),
          b + ": until, got " + u.to_string());
    check(OnlineAnalyzerNode(OnlineNodeType::and_, 0, {-1}).to_string() == "&", b + ": and");
    check(OnlineAnalyzerNode(OnlineNodeType::ap, 0, {-1}, true, below_one()).to_string() == "AP",
          b + ": an ap label");
    ChecksScope off(false);
    check(OnlineAnalyzerNode(OnlineNodeType::not_, 0, {-1}).to_string() == "~", b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_analyzer_node_to_string");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
