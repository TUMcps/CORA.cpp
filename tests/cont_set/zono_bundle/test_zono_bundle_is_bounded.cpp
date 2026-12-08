// test_zono_bundle_is_bounded - ZonoBundle::is_bounded: always true

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonoBundle/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zono_bundle_testing.h" // IWYU pragma: keep

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every bundle is bounded: a single set, the empty one and a batch.
void always_bounded(const std::string &b) {
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}}));
    check(ZonoBundle({Z, Z}).is_bounded(), b + ": a bundle is bounded");
    check(ZonoBundle::empty(2).is_bounded(), b + ": the empty bundle is bounded");
    check(Set(ZonoBundle({Z}))->is_bounded(), b + ": through the set interface");
    check(ZonoBundle({Zonotope::stack({Z, Z})}).is_bounded(), b + ": a batch is bounded");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(always_bounded);
    // the question takes no input to get wrong; with the checks off the answer is the same
    ChecksScope off(false);
    check(ZonoBundle::empty(1).is_bounded(), "is_bounded: the same with the checks off");
    return test::finish("zono_bundle is_bounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
