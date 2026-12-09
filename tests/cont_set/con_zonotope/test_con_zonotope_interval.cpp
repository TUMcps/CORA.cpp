// test_con_zonotope_interval - ConZonotope::interval: the tightest interval enclosure of the set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/interval.m
// PROPERTY: contSet/@conZonotope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: a zonotope's interval; the exact range of a segment; a set without points.
void interval_known(const std::string &b) {
    const ConZonotope plain(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}}));
    check(close(plain.interval().inf(), {0, -1}, 0) && close(plain.interval().sup(), {2, 5}, 0),
          b + ": without constraints the interval enclosure of the zonotope");
    // the segment from (0, 1) to (1, 0): x1 in [0, 1] although xi1 reaches [-1, 1]
    const ConZonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                              Tensor({{1.0, 1.0}}), vec({1.0}));
    const Interval I = segment.interval();
    check(close(I.inf(), {0, 0}, 1e-9) && close(I.sup(), {1, 1}, 1e-9),
          b + ": the exact range of a segment");
    const ConZonotope none(vec({0.0}), Tensor({{1.0}}), Tensor({{1.0}}), vec({3.0}));
    check(none.interval().is_empty(), b + ": no point: the empty interval");
    check(Set(segment)->interval().sup().shape() == Shape{2}, b + ": through the set interface");
    // zero generators and zero rows do not change the interval
    const ConZonotope padded(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.0, 0.0}}),
                             Tensor({{1.0, 1.0, 0.0}, {0.0, 0.0, 0.0}}), vec({1.0, 0.0}));
    check(close(padded.interval().sup(), {1, 1}, 1e-9),
          b + ": zero generators and rows are dropped");
}

/// Stated property: the interval holds every point of the set, and is no larger than the interval
/// that forgets the constraints.
void interval_property(const std::string &b) {
    cora::Rng rng(22);
    for (int k = 0; k < 6; ++k) {
        const ConZonotope cz = test::random_con_zonotope(rng, 3, 5, 2);
        const Interval I = cz.interval();
        const Tensor points = test::sample_points(cz, rng, 200);
        check(test::inside_box(points, I), b + ": every sampled point is in the interval");
        // never larger than the interval enclosure of the zonotope that forgets the constraints
        const Interval loose = ConZonotope(cz.c(), cz.generators()).interval();
        check(test::inside_box(I.inf(), loose) && test::inside_box(I.sup(), loose),
              b + ": inside the interval enclosure of the zonotope");
    }
}

/// A batch with constraints is refused; with the checks off a valid call gives the same interval.
void checks_and_their_switch() {
    const ConZonotope batch(Tensor::zeros({2, 1}), Tensor::ones({2, 1, 2}).matrix_transpose(),
                            Tensor::ones({2, 1, 2}), Tensor::zeros({2, 1}));
    check(test::raises([&] { batch.interval(); }, Error::not_supported),
          "interval: a batch with constraints");
    const ConZonotope plain(Tensor::zeros({2, 1}), Tensor::ones({2, 1, 2}).matrix_transpose());
    check(plain.interval().sup().shape() == Shape{2, 1}, "interval: a batch without constraints");
    const ConZonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                              Tensor({{1.0, 1.0}}), vec({1.0}));
    const Tensor on = segment.interval().sup();
    ChecksScope off(false);
    check(test::close(segment.interval().sup(), on, 0), "interval: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        interval_known(b);
        interval_property(b);
    });
    checks_and_their_switch();
    return test::finish("con_zonotope interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
