// test_stl_interval_plus - the sum of a time interval and another interval

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/plus.m
// PROPERTY: specification/@stlInterval/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/stl_interval.h"
#include "stl_interval_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// Hand-computed cases, and the enclosure of sums on a grid of times.
void run(const std::string &b) {
    check(StlInterval(1, 2, false, true).plus(StlInterval(2, 3)) == StlInterval(3, 5, false, true),
          b + ": plus");
    check(StlInterval(1, 2).plus(1.5) == StlInterval(2.5, 3.5), b + ": number");
    check(StlInterval(1, 2).plus(StlInterval()).is_empty_object(), b + ": empty");
    check(test::raises([] { StlInterval(1, 2).plus(-2.0); }, Error::wrong_input_in_constructor),
          b + ": negative");
    const Interval J(Tensor::from_data({1.0}, {1}), Tensor::from_data({2.0}, {1}));
    check(StlInterval(1, 4, false, true).plus(J) == StlInterval(2, 6, false, true),
          b + ": Interval");
    // an Interval of two dimensions, one that moves the lower bound below zero, and empty operands
    check(test::raises(
              [&] {
                  StlInterval(1, 2).plus(Interval(Tensor::from_data({1.0, 1.0}, {2}),
                                                  Tensor::from_data({2.0, 2.0}, {2})));
              },
              Error::dimension_mismatch),
          b + ": an Interval of two dimensions");
    check(test::raises(
              [&] {
                  StlInterval(1, 2).plus(
                      Interval(Tensor::from_data({-5.0}, {1}), Tensor::from_data({-4.0}, {1})));
              },
              Error::wrong_input_in_constructor),
          b + ": an Interval below zero");
    check(StlInterval().plus(J).is_empty_object() && StlInterval().plus(1.5).is_empty_object(),
          b + ": the empty interval plus an Interval or a number");
    Rng rng(4);
    const std::vector<StlInterval> samples = stl_test::samples(rng);
    // s + r lies in the sum for s in I and r in J
    for (const StlInterval &I : samples) {
        for (const StlInterval &S : samples) {
            for (const double s : stl_test::grid()) {
                for (const double r : stl_test::grid()) {
                    if (stl_test::member(I, s) && stl_test::member(S, r)) {
                        check(stl_test::member(I.plus(S), s + r), b + ": plus encloses");
                    }
                }
            }
        }
    }
    // the same with the checks off
    {
        ChecksScope off(false);
        check(StlInterval(1, 2).plus(1.5) == StlInterval(2.5, 3.5), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_interval_plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
