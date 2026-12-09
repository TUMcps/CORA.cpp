// test_con_zonotope_is_intersecting - ConZonotope::is_intersecting: whether two sets meet

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the segment from (0, 1) to (1, 0) meets the interval [0.4, 2]^2 and misses [0.6,
/// 2]^2, which the segment's interval enclosure still overlaps ('approx').
void is_intersecting_known(const std::string &b) {
    const ConZonotope seg(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{1.0, 1.0}}),
                          vec({1.0}));
    const Interval meets(vec({0.4, 0.4}), vec({2.0, 2.0}));
    const Interval misses(vec({0.6, 0.6}), vec({2.0, 2.0}));
    check(seg.is_intersecting(meets) && !seg.is_intersecting(misses), b + ": an interval");
    check(seg.is_intersecting(misses, "approx"), b + ": the intervals overlap");
    check(!seg.is_intersecting(Interval(vec({2.0, 2.0}), vec({3.0, 3.0})), "approx"),
          b + ": the intervals are apart");
    // a zonotope and a constrained zonotope, then a point and the empty set
    const Zonotope Z(vec({1.0, 1.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    check(seg.is_intersecting(Z) && !seg.is_intersecting(Zonotope(vec({3.0, 3.0}), Z.generators())),
          b + ": a zonotope");
    check(seg.is_intersecting(seg) && !seg.is_intersecting(seg.plus(vec({2.0, 0.0}))),
          b + ": a constrained zonotope");
    check(seg.is_intersecting(vec({0.5, 0.5})).all() && !seg.is_intersecting(vec({1.0, 1.0})).all(),
          b + ": a point");
    // many points: one flag per point, as contains
    const Tensor many({{0.5, 0.5}, {1.0, 1.0}, {0.0, 0.0}});
    check(test::close(seg.is_intersecting(many).tensor(), seg.contains(many).tensor(), 0.0) &&
              seg.is_intersecting(many).tensor().numel() == 3 && !seg.is_intersecting(many).all() &&
              seg.is_intersecting(many).any(),
          b + ": a flag per point");
    check(!seg.is_intersecting(ConZonotope::empty(2)), b + ": the empty set");
    check(Set(seg)->dim() == 2 && cora::sets::is_intersecting(seg, meets),
          b + ": through the registry");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(is_intersecting_known);
    const ConZonotope a(vec({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { a.is_intersecting(a, "fast"); }, Error::wrong_value),
          "is_intersecting: type");
    check(test::raises([&] { a.is_intersecting(a, "exact", -1.0); }, Error::wrong_value),
          "is_intersecting: tol");
    check(
        test::raises([&] { a.is_intersecting(ConZonotope::origin(2)); }, Error::dimension_mismatch),
        "is_intersecting: dimension");
    ChecksScope off(false);
    check(a.is_intersecting(a), "is_intersecting: the same with the checks off");
    return test::finish("con_zonotope is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
