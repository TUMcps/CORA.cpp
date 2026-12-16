// test_online_analyzer_node_observe_set - observations of a set by a leaf of the formula graph

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:observeSet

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

/// Final and tentative observations, a constant, an inner node, a time a parent has taken.
void run(const std::string &b) {
    OnlineAnalyzerNode p(OnlineNodeType::ap, 1, {0}, true, below_one());
    p.observe_set(seg(0, 0.5), StlInterval(0, 1, true, false), 0, false);
    p.observe_set(seg(0.5, 2), StlInterval(1, 2, true, false), 0, false);
    p.observe_set(seg(2, 3), StlInterval(2, 3, true, false), 0, true);
    check(p.signal().at(0.5) == T && p.signal().at(1.5) == U && p.signal().at(2.5) == I,
          b + ": true, unknown, the tentative one not yet");
    // the tentative observation becomes final on make_valid
    check(!p.propagate({}, StlInterval(2, 3)).has_value() && p.signal().at(2.5) == F,
          b + ": made final by propagate");
    // a constant observes nothing
    OnlineAnalyzerNode t(OnlineNodeType::true_, 1, {0});
    t.observe_set(seg(5, 6), StlInterval(0, 1), 0, false);
    check(t.signal().at(0) == T, b + ": a constant");
    // an inner node, and a time a parent has taken, are refused
    OnlineAnalyzerNode n(OnlineNodeType::not_, 0, {-1});
    check(test::raises([&] { n.observe_set(seg(0, 1), StlInterval(0, 1), 0, false); },
                       Error::not_supported),
          b + ": an inner node");
    p.set_propagated(0, StlInterval(0, 2));
    check(test::raises([&] { p.observe_set(seg(0, 1), StlInterval(1, 3), 0, false); },
                       Error::special_error),
          b + ": a taken time");
    ChecksScope off(false);
    OnlineAnalyzerNode q(OnlineNodeType::ap, 1, {0}, true, below_one());
    q.observe_set(seg(0, 0.5), StlInterval(0, 1), 0, false);
    check(q.signal().at(0.5) == T, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_analyzer_node_observe_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
