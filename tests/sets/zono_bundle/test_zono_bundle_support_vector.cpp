// test_zono_bundle_support_vector - the point of a ZonoBundle that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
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
    const Zonotope Z(vec({0.0, 0.0}), Tensor::eye(2)), moved(vec({1.0, 0.0}), Tensor::eye(2));
    test::check_support_vector(ZonoBundle({Z, moved}), {-1.0, 1.0}, {0.0, 1.0}, b + ": by hand");
    test::check_support_vector(ZonoBundle({Z}), {1.0, 1.0}, {1.0, 1.0}, b + ": one member");
    test::check_no_point(ZonoBundle({Z, Zonotope(vec({5.0, 0.0}), Tensor::eye(2))}), b);
    // a direction of another dimension, and the checks off
    check(test::raises([&] { ZonoBundle({Z}).support_vector(vec({1.0})); },
                       Error::dimension_mismatch),
          b + ": a wrong direction");
    const ChecksScope off(false);
    check(ZonoBundle({Z}).support_vector(vec({0.0, 1.0})).x.numel() == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("zono_bundle support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
