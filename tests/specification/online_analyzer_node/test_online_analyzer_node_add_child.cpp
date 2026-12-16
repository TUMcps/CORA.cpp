// test_online_analyzer_node_add_child - a node of the formula graph: its constructor, children

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:onlineAnalyzerNode
// CORA: specification/onlineAnalyzerNode.m:addChild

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

/// The constructor, the children in order, and the invalid inputs.
void run(const std::string &b) {
    const OnlineAnalyzerNode t(OnlineNodeType::true_, 1, {0});
    check(t.signal().at(5) == T && t.prop().size() == 1 && t.prop()[0].is_empty_object(),
          b + ": true, nothing propagated");
    check(OnlineAnalyzerNode(OnlineNodeType::false_, 1, {0}).signal().at(0) == F, b + ": false");
    OnlineAnalyzerNode u(OnlineNodeType::until, 0, {-1}, true, std::nullopt, StlInterval(0, 2));
    check(u.signal().at(0) == I && u.interval().has_value(), b + ": an until, inconclusive");
    u.add_child(1);
    u.add_child(2);
    check(u.children() == std::vector<int64_t>{1, 2}, b + ": the children in order");
    // a missing or superfluous proposition or window, and a negative index, are refused
    check(test::raises([] { OnlineAnalyzerNode(OnlineNodeType::ap, 0, {-1}); },
                       Error::wrong_input_in_constructor),
          b + ": an ap without proposition");
    check(test::raises([] { OnlineAnalyzerNode(OnlineNodeType::until, 0, {-1}); },
                       Error::wrong_input_in_constructor),
          b + ": an until without window");
    check(test::raises([] { OnlineAnalyzerNode(OnlineNodeType::not_, -1, {-1}); },
                       Error::wrong_input_in_constructor),
          b + ": a negative index");
    check(test::raises([&] { u.add_child(-1); }, Error::wrong_value), b + ": a negative child");
    ChecksScope off(false);
    u.add_child(3);
    check(u.children().size() == 3, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_analyzer_node_add_child");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
