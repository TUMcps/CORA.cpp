// test_ellipsoid_is_bounded - Ellipsoid::is_bounded: always true

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@ellipsoid/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h" // IWYU pragma: keep
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        check(Ellipsoid(Tensor({{1.0}})).is_bounded(), b + ": a ball");
        check(Ellipsoid::empty(2).is_bounded(), b + ": the empty ellipsoid");
        const Set S = Ellipsoid(Tensor({{1.0, 0.0}, {0.0, 0.0}}));
        check(S->is_bounded(), b + ": through the interface of every set");
    });
    // no input to get wrong; the same with the checks off
    ChecksScope off(false);
    check(Ellipsoid(Tensor({{1.0}})).is_bounded(), "is_bounded: the same with the checks off");
    return test::finish("ellipsoid is_bounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
