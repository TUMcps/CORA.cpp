// test_online_analyzer_node_set_propagated - the times the parents of a node have taken

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:setPropagated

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

/// The times every parent took are dropped; a shrinking interval or no parent is refused.
void run(const std::string &b) {
    const FourValuedSignal tt = FourValuedSignal::uniform_signal(T);
    OnlineAnalyzerNode n(OnlineNodeType::not_, 1, {0});
    n.propagate({tt}, StlInterval());
    n.add_parent(2);
    n.set_propagated(0, StlInterval(0, 2));
    check(n.signal().at(1) == F, b + ": one parent took [0, 2]");
    n.set_propagated(2, StlInterval(0, 1));
    check(n.signal().at(0.5) == I && n.signal().at(1.5) == F, b + ": both took [0, 1]");
    check(test::raises([&] { n.set_propagated(0, StlInterval(0, 1)); }, Error::special_error),
          b + ": shrinking");
    check(test::raises([&] { n.set_propagated(7, StlInterval(0, 1)); }, Error::wrong_value),
          b + ": no parent");
    // drop_propagated off keeps the signal
    OnlineAnalyzerNode k(OnlineNodeType::not_, 1, {0}, false);
    k.propagate({tt}, StlInterval());
    k.set_propagated(0, StlInterval(0, 2));
    check(k.signal().at(1) == F, b + ": kept without dropping");
    ChecksScope off(false);
    k.set_propagated(0, StlInterval(0, 3));
    check(k.prop()[0] == StlInterval(0, 3), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_analyzer_node_set_propagated");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
