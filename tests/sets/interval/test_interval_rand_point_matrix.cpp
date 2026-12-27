// test_interval_rand_point_matrix - random matrices of an interval matrix
//
// The shape of the points, every point in the set, every extreme entry at a bound, the refusals.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@intervalMatrix/randPoint.m
// PROPERTY: matrixSet/@intervalMatrix/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval matrix [-1, 2] x [0, 1] as one row.
Interval aux_interval() { return Interval::matrix(Tensor({{-1.0, 0.0}}), Tensor({{2.0, 1.0}})); }

/// Points of both types.
void aux_points() {
    Rng rng(3);
    const Interval A = aux_interval();
    const Tensor q = A.rand_point(50, "standard", rng);
    check(q.shape() == Shape{50, 1, 2} && A.rand_point(3, rng).shape() == Shape{3, 1, 2},
          "points of an interval matrix are matrices");
    bool held = true;
    for (int64_t k = 0; k < 50; ++k) {
        held = held && A.contains(q.slice(0, k, k + 1).squeeze(0)).all();
    }
    check(held, "the points are in the interval matrix");
}

/// Every extreme entry is a bound, and both bounds are drawn.
void aux_extreme() {
    Rng rng(4);
    const std::vector<double> x = aux_interval().rand_point(64, "extreme", rng).data();
    bool bounds = true, low = false, high = false;
    for (std::size_t k = 0; k < x.size(); k += 2) {
        bounds = bounds && (x[k] == -1.0 || x[k] == 2.0) && (x[k + 1] == 0.0 || x[k + 1] == 1.0);
        low = low || x[k] == -1.0;
        high = high || x[k] == 2.0;
    }
    check(bounds && low && high, "extreme: every entry at a bound");
    check(raises([&] { aux_interval().rand_point(2, "uniform", rng); }, Error::wrong_value),
          "unknown type");
    const Tensor ends = Interval(Tensor({0.0}), Tensor({1.0})).rand_point(2, "extreme", rng);
    check(ends.data()[0] + ends.data()[1] == 1.0, "extreme of a vector interval: both ends");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_points();
        aux_extreme();
    });
    return test::finish("interval rand_point_matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
