// test_ellipsoid_support_vector - the point of a Ellipsoid that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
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
    const Ellipsoid ball(vec({1.0, 0.0}), Tensor({{4.0, 0.0}, {0.0, 4.0}}));
    test::check_support_vector(ball, {3.0, 4.0}, {2.2, 1.6}, b + ": a ball");
    const Ellipsoid flat(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 0.0}}));
    test::check_support_vector(flat, {0.0, 1.0}, {1.0, 2.0}, b + ": flat along d");
    const Ellipsoid point(vec({1.0, 2.0}), Tensor({{0.0, 0.0}, {0.0, 0.0}}));
    test::check_support_vector(point, {1.0, 1.0}, {1.0, 2.0}, b + ": a point");
    test::check_no_point(Ellipsoid::empty(2), b);
    // a direction of another dimension, and the checks off
    check(test::raises([&] { ball.support_vector(vec({1.0})); }, Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(ball.support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("ellipsoid support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
