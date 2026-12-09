// test_interval_min - interval min: the elementwise smaller of two intervals

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/min.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void min_takes_the_smaller_bounds(const std::string &b) {
    const Interval I(vec({0.0, -1.0}), vec({2.0, 1.0})), J(vec({1.0, -2.0}), vec({3.0, 0.0}));
    const Interval R = I.min(J);
    check(close(R.inf(), std::vector<double>{0, -2}) && close(R.sup(), std::vector<double>{2, 0}),
          b + ": [min(inf, inf2), min(sup, sup2)]");
    const Interval Q = I.min(vec({1.0, 0.5}));
    check(close(Q.inf(), std::vector<double>{0, -1}) && close(Q.sup(), std::vector<double>{1, 0.5}),
          b + ": a column of numbers");
    check(close(I.min(Tensor::from_data({0.5}, {1, 1})).inf(), std::vector<double>{0, -1}),
          b + ": one number for every coordinate");
    const Zonotope Z(vec({3.0, 3.0}), Tensor::from_data({1, 0, 0, 1}, {2, 2}));
    check(close(I.min(Z).inf(), std::vector<double>{0, -1}) &&
              close(I.min(Z).sup(), std::vector<double>{2, 1}),
          b + ": another set by its interval hull");
    check(close(I.min(), I.inf()), b + ": without an argument the lower bound");
    const Interval S = Interval::stack({I, J}).min(J);
    // a batch
    check(S.inf().shape() == std::vector<int64_t>({2, 2}) &&
              close(S.sup().slice(0, 0, 1).reshape({2}), R.sup()),
          b + ": a batch");
}

/// A set or an array of the wrong dimension is refused; the checks off give the same.
void checks_and_their_switch() {
    const Interval I(vec({0.0, -1.0}), vec({2.0, 1.0}));
    check(test::raises([&] { I.min(Interval(vec({0.0}), vec({1.0}))); }, Error::dimension_mismatch),
          "min: an interval of dimension 1");
    check(test::raises([&] { I.min(vec({1.0, 2.0, 3.0})); }, Error::dimension_mismatch),
          "min: three numbers for two coordinates");
    const Tensor on = I.min(vec({1.0, 0.5})).sup();
    ChecksScope off(false);
    check(close(I.min(vec({1.0, 0.5})).sup(), on, 0), "min: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(min_takes_the_smaller_bounds);
    checks_and_their_switch();
    return test::finish("interval min");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
