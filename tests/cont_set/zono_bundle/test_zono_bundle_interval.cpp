// test_zono_bundle_interval - ZonoBundle::interval: the interval enclosure of a bundle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zono_bundle_testing.h" // IWYU pragma: keep

#include <optional>
#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The intervals [-2, 2] x [-1, 1] and [-1, 3] x [-1, 1] meet in [-1, 2] x [-1, 1].
void intersection_of_boxes(const std::string &b) {
    const Zonotope Z1(vec({0.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 1.0}}));
    const Zonotope Z2(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {1.0, 1.0}}));
    const Interval I = ZonoBundle({Z1, Z2}).interval();
    check(close(I.inf(), {-1.0, -1.0}, 0) && close(I.sup(), {2.0, 1.0}, 0),
          b + ": [-1, 2] x [-1, 1]");
    check(ZonoBundle({Z1}).interval().inf().data() == Z1.interval().inf().data(),
          b + ": one member: its own interval");
    const Zonotope far(vec({10.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(ZonoBundle({Z1, far}).interval().is_empty(),
          b + ": disjoint intervals give the empty interval");
    check(Set(ZonoBundle({Z1, Z2}))->interval().is_empty() == false, b + ": through the interface");
}

/// A batch of bundles gives the batch of intervals, member by member.
void batch(const std::string &b) {
    Rng rng(24);
    const Zonotope A1 = Zonotope::generate_random(rng, 2, std::nullopt, 3),
                   A2 = Zonotope::generate_random(rng, 2, std::nullopt, 3);
    const Zonotope B1 = Zonotope::generate_random(rng, 2, std::nullopt, 3),
                   B2 = Zonotope::generate_random(rng, 2, std::nullopt, 3);
    const Interval boxes =
        ZonoBundle({Zonotope::stack({A1, A2}), Zonotope::stack({B1, B2})}).interval();
    const Interval second = ZonoBundle({A2, B2}).interval();
    if (second.is_empty() || boxes.is_empty()) {
        return;
    }
    check(close(boxes.inf().slice(0, 1, 2).squeeze(0), second.inf(), 0),
          b + ": member 2 of a batch");
}

/// The call takes no input; with the checks off the interval is the same.
void switch_off() {
    const Zonotope Z(vec({0.0}), Tensor({{1.0}}));
    ChecksScope off(false);
    check(close(ZonoBundle({Z, Z}).interval().sup(), {1.0}, 0),
          "interval: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        intersection_of_boxes(b);
        batch(b);
    });
    switch_off();
    return test::finish("zono_bundle interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
