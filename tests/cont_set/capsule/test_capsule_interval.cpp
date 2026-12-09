// test_capsule_interval - Capsule interval: the tightest interval enclosure of a capsule

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@capsule/interval.m
// PROPERTY: contSet/@capsule/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdlib>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: c +- (|g| + r) per coordinate; a ball and a point; the empty capsule.
void interval_known(const std::string &b) {
    const Capsule C(vec({1.0, 2.0}), vec({1.0, -2.0}), 0.5);
    const Interval I = C.interval();
    check(close(I.inf(), {-0.5, -0.5}, 0) && close(I.sup(), {2.5, 4.5}, 0),
          b + ": the segment's reach plus the radius");
    const Interval ball = Capsule(vec({1.0, 2.0}), vec({0.0, 0.0}), 0.25).interval();
    check(close(ball.inf(), {0.75, 1.75}, 0) && close(ball.sup(), {1.25, 2.25}, 0), b + ": a ball");
    const Interval point = Capsule(vec({1.0, 2.0})).interval();
    check(close(point.inf(), {1, 2}, 0) && close(point.sup(), {1, 2}, 0), b + ": a point");
    check(Capsule::empty(2).interval().is_empty(), b + ": the empty capsule");
    const Tensor c = Tensor::from_data({0, 0, 1, 1}, {2, 2});
    const Interval batch = Capsule(c, Tensor::ones({2, 2}), 0.5).interval();
    check(close(batch.inf(), {-1.5, -1.5, -0.5, -0.5}, 0), b + ": a batch");
}

/// Stated property: the interval contains random points of the capsule and the corners of the
/// segment's ball reach it (it is the smallest interval).
void interval_property(const std::string &b) {
    Rng rng(13);
    for (int k = 0; k < 8; ++k) {
        const Capsule C = test::random_capsule(rng, 3);
        const Interval I = C.interval();
        check(I.contains(C.center()), b + ": the center is in the interval");
        const Tensor points = test::sample_points(C, rng, 20);
        for (int j = 0; j < 20; ++j) {
            check(I.contains(points.slice(-2, j, j + 1).squeeze(-2)),
                  b + ": a sampled point is in the interval");
        }
        // the point of the capsule furthest in direction i touches the interval
        const std::vector<double> c = C.c().data(), g = C.generator().data();
        const double r = C.r().data()[0];
        for (int i = 0; i < 3; ++i) {
            const double top = c[i] + std::abs(g[i]) + r;
            check(close(I.sup().data()[i], top, 1e-12), b + ": the bound is attained");
        }
    }
}

/// A batch with an empty member has no interval; with the checks off a valid call gives the same
/// interval.
void checks_and_their_switch() {
    const Capsule mixed =
        Capsule::stack({Capsule::empty(2), Capsule(vec({0.0, 0.0}), vec({0.0, 0.0}), 1.0)});
    check(test::raises([&] { mixed.interval(); }, Error::not_supported),
          "interval: a batch with an empty member has no interval");
    const Capsule C(vec({1.0, 2.0}), vec({1.0, -2.0}), 0.5);
    const Interval on = C.interval();
    ChecksScope off(false);
    check(close(C.interval().sup(), on.sup(), 0), "interval: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        interval_known(b);
        interval_property(b);
    });
    checks_and_their_switch();
    return test::finish("capsule interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
