// test_fullspace_support_vector - the point of a Fullspace that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/fullspace/fullspace.h"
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
    const Fullspace F(2);
    const Tensor d = vec({1.0, 0.0});
    check(F.support_vector(d).x.data() == std::vector<double>{kInf, 0.0}, b + ": upper");
    check(F.support_vector(d, "lower").x.data() == std::vector<double>{-kInf, 0.0}, b + ": lower");
    // a direction of another dimension, and the checks off
    check(test::raises([&] { F.support_vector(vec({1.0})); }, Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(F.support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("fullspace support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
