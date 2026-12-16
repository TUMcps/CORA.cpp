// test_online_analyzer_node_to_string - the label of a node of the formula graph

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:toStr

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "online_analyzer_node_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using namespace node_test;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The label of each type.
void run(const std::string &b) {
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
