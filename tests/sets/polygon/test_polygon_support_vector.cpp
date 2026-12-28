// test_polygon_support_vector - the point of a Polygon that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "sets/cont_set/support_vector_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// By hand, on every backend.
void by_hand(const std::string &b) {
    const Polygon triangle(Tensor({{0.0, 0.0}, {2.0, 0.0}, {0.0, 1.0}}));
    test::check_support_vector(triangle, {1.0, 1.0}, {2.0, 0.0}, b + ": by hand");
    test::check_support_vector(triangle, {0.0, 1.0}, {0.0, 1.0}, b + ": the top");
    test::check_no_point(Polygon::empty(), b);
    // a direction of another dimension, and the checks off
    check(test::raises([&] { triangle.support_vector(vec({1.0})); }, Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(triangle.support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("polygon support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
