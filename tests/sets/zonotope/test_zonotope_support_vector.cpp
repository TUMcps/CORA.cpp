// test_zonotope_support_vector - the point of a Zonotope that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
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
    const Zonotope Z(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}}));
    test::check_support_vector(Z, {1.0, 0.5}, {3.0, 1.0}, b + ": by hand");
    // a generator orthogonal to the direction has the factor 0
    const SupportVector best = Z.support_vector(vec({1.0, 0.0}));
    check(best.factors && test::close(*best.factors, {1.0, 0.0, -1.0}), b + ": factors");
    test::check_support_vector(Zonotope(vec({1.0, 2.0}), Tensor({{0.0, 0.0}})), {1.0, 1.0},
                               {1.0, 2.0}, b + ": a point");
    // a direction of another dimension, and the checks off
    check(test::raises([&] { Z.support_vector(vec({1.0})); }, Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(Z.support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("zonotope support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
