// test_online_analyzer_node_add_parent - the parents of a node of the formula graph

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:addParent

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

/// Each parent has its own propagated interval; the root is -1.
void run(const std::string &b) {
    OnlineAnalyzerNode u(OnlineNodeType::not_, 1, {-1});
    u.add_parent(4);
    check(u.parents() == std::vector<int64_t>{-1, 4} && u.prop().size() == 2 &&
              u.prop()[1].is_empty_object(),
          b + ": a second parent, nothing propagated to it");
    check(test::raises([&] { u.add_parent(-2); }, Error::wrong_value), b + ": below the root");
    ChecksScope off(false);
    u.add_parent(5);
    check(u.parents().size() == 3, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_analyzer_node_add_parent");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
