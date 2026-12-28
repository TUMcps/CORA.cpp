// test_empty_set_support_vector - the point of a EmptySet that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/empty_set/empty_set.h"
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
    test::check_no_point(EmptySet(2), b);
    check(EmptySet(2).support_vector(vec({1.0, 0.0})).value.item() == -kInf, b + ": the value");
    // a direction of another dimension, and the checks off
    check(test::raises([&] { EmptySet(2).support_vector(vec({1.0})); }, Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(EmptySet(2).support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("empty_set support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
