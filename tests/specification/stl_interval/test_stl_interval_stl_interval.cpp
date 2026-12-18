// test_stl_interval_stl_interval - the constructor forms and normalizations

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/stlInterval.m
// CORA: contSet/@interval/stlInterval.m
// PROPERTY: contSet/@interval/stlInterval.m
// CORA: specification/@stlInterval/dim.m
// CORA: specification/@stlInterval/isemptyobject.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl_interval.h"
#include "stl_interval_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// The forms of the constructor, the normalizations and the errors.
void run(const std::string &b) {
    // a point, open and half open ends, the empty interval by order, an infinite bound open
    const StlInterval p(1);
    check(p.lower() == 1 && p.upper() == 1 && p.left_closed() && p.right_closed(), b + ": point");
    check(!StlInterval(0, 1, false).left_closed() && !StlInterval(0, 1, false).right_closed(),
          b + ": open");
    check(StlInterval(0, 1, true, false).left_closed() &&
              !StlInterval(0, 1, true, false).right_closed(),
          b + ": half open");
    check(StlInterval(2, 1).is_empty_object(), b + ": lb > ub is empty");
    check(StlInterval(1, 1, false, true).is_empty_object(), b + ": an open point is empty");
    check(!StlInterval(0, stl_test::kInf).right_closed(), b + ": an infinite bound is open");
    check(StlInterval(stl_test::kInf, stl_test::kInf).is_empty_object(),
          b + ": infinite lower bound");
    check(StlInterval().dim() == 1 && StlInterval().is_empty_object(), b + ": dim and empty");
    // the errors of CORA's constructor
    check(test::raises([] { StlInterval(-1, 1); }, Error::wrong_input_in_constructor),
          b + ": negative");
    check(test::raises([] { StlInterval(std::nan(""), 1); }, Error::wrong_input_in_constructor),
          b + ": NaN");
    // the closed interval of a one-dimensional interval (CORA's stlInterval(I)), and the errors
    const StlInterval from_interval{
        sets::Interval(Tensor::from_data({1.0}, {1}), Tensor::from_data({2.0}, {1}))};
    check(from_interval.lower() == 1 && from_interval.upper() == 2 && from_interval.left_closed() &&
              from_interval.right_closed(),
          b + ": from an interval");
    check(test::raises([] { StlInterval(sets::Interval::origin(2)); }, Error::wrong_value),
          b + ": a two-dimensional interval");
    // random one-dimensional intervals keep their bounds
    Rng rng(4);
    for (int k = 0; k < 5; ++k) {
        std::vector<double> x(2);
        rng.uniform(x.data(), x.size(), 0.0, 5.0);
        const double lo = std::min(x[0], x[1]), hi = std::max(x[0], x[1]);
        const StlInterval R{
            sets::Interval(Tensor::from_data({lo}, {1}), Tensor::from_data({hi}, {1}))};
        check(R.lower() == lo && R.upper() == hi, b + ": random bounds");
    }
    // the same with the checks off
    {
        ChecksScope off(false);
        check(StlInterval(1, 2).upper() == 2, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_interval_stl_interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
