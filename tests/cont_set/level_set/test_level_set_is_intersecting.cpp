// test_level_set_is_intersecting - LevelSet is_intersecting: intervals, with the '==' rows decided

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@levelSet/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "level_set_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const LevelSet circ(test::circle(0, 0, 1), 2, CompOp::eq);
        // the interval [1, 2] x [0, 0] touches the circle at (1, 0): inf f = 0 (CORA missed this)
        check(circ.is_intersecting(Interval(vec({1.0, 0.0}), vec({2.0, 0.0}))),
              b + ": an interval that touches the circle");
        check(!circ.is_intersecting(test::box({2, 2}, {3, 3})), b + ": an interval outside");
        check(!circ.is_intersecting(test::box({-0.1, -0.1}, {0.1, 0.1})),
              b + ": an interval inside");
        check(circ.is_intersecting(test::box({0, 0}, {2, 2})), b + ": an interval that crosses");
        // '<=' and '<' differ at inf f = 0
        const LevelSet disc(test::circle(0, 0, 1), 2, CompOp::le),
            open(test::circle(0, 0, 1), 2, CompOp::lt);
        const Interval touch(vec({1.0, 0.0}), vec({2.0, 0.0}));
        check(disc.is_intersecting(touch) && !open.is_intersecting(touch), b + ": '<=' versus '<'");
        // any set goes through its interval
        const Zonotope Z(vec({3.0, 3.0}), Tensor::from_data({0.5, 0, 0, 0.5}, {2, 2}));
        check(!circ.is_intersecting(Z), b + ": a zonotope outside");
        // all rows must pass: the circle and the half-plane x <= -2 do not meet the interval
        const LevelSet two({test::circle(0, 0, 1), Expr::var(0) + 2.0}, 2,
                           {CompOp::eq, CompOp::le});
        check(!two.is_intersecting(test::box({0, 0}, {2, 2})), b + ": two rows");
    });
    const LevelSet circ(test::circle(0, 0, 1), 2, CompOp::eq);
    check(test::raises([&] { circ.is_intersecting(Interval(vec({0.0}), vec({1.0}))); },
                       Error::dimension_mismatch),
          "is_intersecting: dimension");
    ChecksScope off(false);
    check(circ.is_intersecting(test::box({0, 0}, {2, 2})),
          "is_intersecting: valid with checks off");
    return test::finish("level_set is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
