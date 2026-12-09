// test_level_set_contains - LevelSet contains: points and intervals, with the '==' rows decided

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@levelSet/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "level_set_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // the unit disc f <= 0
        const LevelSet disc(test::circle(0, 0, 1), 2, CompOp::le);
        check(disc.contains(Tensor::from_data({0, 0.5, 1, 0}, {2, 2})).all(),
              b + ": points of the disc");
        check(test::close(disc.contains(Tensor::from_data({0, 0, 2, 0, 0.5, 0.5}, {3, 2})).tensor(),
                          {1.0, 0.0, 1.0}),
              b + ": a flag per point");
        check(!disc.contains(Tensor::from_data({2, 0}, {1, 2})).all(), b + ": a point outside");
        check(disc.contains(test::box({-0.5, -0.5}, {0.5, 0.5})), b + ": an interval inside");
        check(!disc.contains(test::box({0, 0}, {1, 1})), b + ": an interval that leaves");
        // the open disc excludes the circle itself
        const LevelSet open(test::circle(0, 0, 1), 2, CompOp::lt);
        check(!open.contains(test::box({0, 0}, {0.8, 0.8})) &&
                  open.contains(test::box({0, 0}, {0.5, 0.5})),
              b + ": '<' needs sup f < 0");
        // a circle holds its points, an interval only if f vanishes on it (CORA accepted sup f < 0)
        const LevelSet circ(test::circle(0, 0, 1), 2, CompOp::eq);
        check(circ.contains(Tensor::from_data({1, 0}, {1, 2})).all(),
              b + ": a point on the circle");
        check(!circ.contains(test::box({0, 0}, {0.1, 0.1})),
              b + ": '==' rejects an interval with f < 0");
        check(circ.contains(test::box({1, 0}, {1, 0})),
              b + ": '==' accepts a point interval on it");
        // the empty interval is inside every level set
        check(disc.contains(Interval::empty(2)), b + ": the empty interval");
    });
    const LevelSet disc(test::circle(0, 0, 1), 2, CompOp::le);
    check(test::raises([&] { disc.contains(Tensor::zeros({1, 3})); }, Error::dimension_mismatch),
          "contains: points of another dimension");
    check(test::raises([&] { disc.contains(test::box({0}, {1})); }, Error::dimension_mismatch),
          "contains: an interval of another dimension");
    ChecksScope off(false);
    check(disc.contains(Tensor::zeros({1, 2})).all(), "contains: valid with checks off");
    return test::finish("level_set contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
