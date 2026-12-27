// test_con_zonotope_support_vector - the point of a ConZonotope that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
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
    // a1 + a2 = 1: the unit square cut to the segment from (1, 0) to (0, 1)
    const ConZonotope cz(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{1.0, 1.0}}),
                         vec({1.0}));
    test::check_support_vector(cz, {1.0, 0.0}, {1.0, 0.0}, b + ": a constraint");
    check(test::close(*cz.support_vector(vec({1.0, 0.0})).factors, {1.0, 0.0}), b + ": factors");
    // a direction orthogonal to all generators: the point still obeys a1 = 1
    const ConZonotope flat(vec({0.0, 0.0}), Tensor({{1.0, 0.0}}), Tensor({{1.0}}), vec({1.0}));
    test::check_support_vector(flat, {0.0, 1.0}, {1.0, 0.0}, b + ": orthogonal");
    // without constraints the zonotope
    test::check_support_vector(ConZonotope(Zonotope(vec({0.0, 1.0}), Tensor::eye(2))), {1.0, 2.0},
                               {1.0, 2.0}, b + ": no constraint");
    test::check_no_point(ConZonotope::empty(2), b);
    // a direction of another dimension, and the checks off
    check(test::raises([&] { cz.support_vector(vec({1.0})); }, Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(cz.support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("con_zonotope support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
