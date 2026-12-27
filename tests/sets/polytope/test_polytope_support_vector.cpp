// test_polytope_support_vector - the point of a Polytope that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/support_vector_testing.h"
#include "testing.h"

#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// By hand, on every backend.
void by_hand(const std::string &b) {
    const Interval box(vec({0.0, -1.0}), vec({2.0, 1.0}));
    test::check_support_vector(Polytope(box), {1.0, -2.0}, {2.0, -1.0}, b + ": halfspaces");
    test::check_support_vector(Polytope(box.vertices()), {1.0, -2.0}, {2.0, -1.0},
                               b + ": vertices");
    // x1 <= 1: bounded along (1, 0), not along (0, 1)
    const Polytope half(Tensor({{1.0, 0.0}}), vec({1.0}));
    check(test::close(half.support_vector(vec({1.0, 0.0})).x.data()[0], 1.0), b + ": a halfspace");
    check(half.support_vector(vec({0.0, 1.0})).x.data() == std::vector<double>{0.0, kInf},
          b + ": unbounded");
    test::check_no_point(Polytope::empty(2), b);
    // a direction of another dimension, and the checks off
    check(test::raises([&] { half.support_vector(vec({1.0})); }, Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(half.support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("polytope support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
