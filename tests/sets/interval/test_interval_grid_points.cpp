// test_interval_grid_points - Interval::grid_points: the points of a uniform grid
//
// Hand cases: [0, 2] x [0, 1] with 3 and 2 values, a width of zero, one value, an empty interval;
// the stated property on random intervals: the points are in the interval, include its corners, and
// number the product of the values.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/gridPoints.m
// PROPERTY: contSet/@interval/gridPoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Values per coordinate, a flat coordinate, one value and the empty interval.
void hand_cases(const std::string &b) {
    const Interval I(vec({0.0, 0.0}), vec({2.0, 1.0}));
    const Tensor expected = Tensor::from_data({0, 0, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1}, {6, 2});
    check(close(I.grid_points({3, 2}), expected), b + ": 3 x 2 values, first coordinate slowest");
    check(close(I.grid_points({1}), Tensor::from_data({1.0, 0.5}, {1, 2})),
          b + ": one value is the center");
    const Interval flat(vec({0.0, 3.0}), vec({1.0, 3.0}));
    check(close(flat.grid_points({2}), Tensor::from_data({0, 3, 1, 3}, {2, 2})),
          b + ": a flat coordinate");
    check(Interval::empty(2).grid_points({4}).size(0) == 0, b + ": the empty interval");
}

/// The points of a random interval lie in it, with its corners, and there are as many as asked.
void property(const std::string &b) {
    Rng rng(7);
    for (int k = 0; k < 4; ++k) {
        const Interval I = Interval::generate_random(rng, 3);
        const Tensor P = I.grid_points({2, 3, 2});
        check(P.size(0) == 12 && I.contains(P, "exact", 1e-12).all(), b + ": twelve points inside");
        check(close(P.slice(0, 0, 1).reshape({3}), I.inf()) &&
                  close(P.slice(0, 11, 12).reshape({3}), I.sup()),
              b + ": the corners are the first and the last");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        property(b);
    });
    const Interval I(vec({0.0, 0.0}), vec({1.0, 1.0}));
    check(test::raises([&] { I.grid_points({0}); }, Error::wrong_value),
          "grid_points: zero values");
    check(test::raises([&] { I.grid_points({2, 2, 2}); }, Error::wrong_value),
          "grid_points: the wrong number of entries");
    {
        ChecksScope off(false);
        check(close(I.grid_points({2}).size(0), 4), "grid_points: the same with the checks off");
    }
    return test::finish("interval grid_points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
