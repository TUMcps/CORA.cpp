// test_online_analyzer_node_propagate - the signal of an inner node from those of its children

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:propagate

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "online_analyzer_node_testing.h"
#include "testing.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using namespace node_test;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The negation, and, or, until; the arity of an until.
void run(const std::string &b) {
    const FourValuedSignal tt = FourValuedSignal::uniform_signal(T);
    const FourValuedSignal ff = FourValuedSignal::uniform_signal(F);
    OnlineAnalyzerNode n(OnlineNodeType::not_, 1, {0});
    const auto c = n.propagate({tt}, StlInterval());
    check(n.signal().at(3) == F && c.has_value() &&
              c->upper() == std::numeric_limits<double>::infinity(),
          b + ": the negation, conclusive everywhere");
    OnlineAnalyzerNode a(OnlineNodeType::and_, 0, {-1});
    a.propagate({tt, ff}, StlInterval());
    OnlineAnalyzerNode o(OnlineNodeType::or_, 0, {-1});
    o.propagate({tt, ff}, StlInterval());
    check(a.signal().at(0) == F && o.signal().at(0) == T, b + ": and, or");
    // an until over [0, 1]
    OnlineAnalyzerNode u(OnlineNodeType::until, 0, {-1}, true, std::nullopt, StlInterval(0, 1));
    u.propagate({tt, tt}, StlInterval());
    check(u.signal().at(0) == T, b + ": until");
    check(test::raises([&] { u.propagate({tt}, StlInterval()); }, Error::wrong_value),
          b + ": an until of one signal");
    ChecksScope off(false);
    OnlineAnalyzerNode m(OnlineNodeType::not_, 1, {0});
    m.propagate({ff}, StlInterval());
    check(m.signal().at(0) == T, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_online_analyzer_node_propagate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
