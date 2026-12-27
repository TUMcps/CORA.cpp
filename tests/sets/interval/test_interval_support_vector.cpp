// test_interval_support_vector - the point of a Interval that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/cont_set/support_vector_testing.h"
#include "testing.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// By hand, on every backend.
void by_hand(const std::string &b) {
    test::check_support_vector(Interval(vec({0.0, -1.0}), vec({2.0, 1.0})), {1.0, -2.0},
                               {2.0, -1.0}, b + ": by hand");
    // [0, Inf] x [-1, 1]: an unbounded coordinate that does not count has a finite point
    const Interval I(vec({0.0, -1.0}), vec({kInf, 1.0}));
    test::check_support_vector(I, {0.0, 1.0}, {0.0, 1.0}, b + ": a side that does not count");
    check(I.support_vector(vec({1.0, 0.0})).x.data()[0] == kInf, b + ": an unbounded side");
    test::check_no_point(Interval::empty(2), b);
    // a direction of another dimension, and the checks off
    check(test::raises([&] { I.support_vector(vec({1.0})); }, Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(I.support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("interval support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
