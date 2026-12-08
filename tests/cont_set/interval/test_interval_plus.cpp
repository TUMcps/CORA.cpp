// test_interval_plus - interval plus: the Minkowski sum

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void plus_is_the_minkowski_sum(const std::string &b) {
    const Interval A(vec({0.0, 1.0}), vec({1.0, 3.0})), B(vec({-2.0, 0.5}), vec({0.0, 0.5}));
    const Interval S = A.plus(B);
    check(close(S.inf(), std::vector<double>{-2.0, 1.5}) &&
              close(S.sup(), std::vector<double>{1.0, 3.5}),
          b + ": bounds add");
}

/// Sets of different dimensions are refused; with the checks off the sum is the same.
void checks_and_their_switch() {
    const Interval S = Interval(test::vec({0, -1}), test::vec({1, 1})),
                   S3 = Interval(test::vec({0, -1, 0}), test::vec({1, 1, 2}));
    check(test::raises([&] { S.plus(S3); }, Error::dimension_mismatch), "plus: dimensions 2 and 3");
    const Tensor on = S.plus(S).center();
    ChecksScope off(false);
    check(test::close(S.plus(S).center(), on, 0), "plus: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { plus_is_the_minkowski_sum(b); });
    checks_and_their_switch();
    return test::finish("interval plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
