// test_polytope_methods - own order reductions of a polytope by name

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An own reduction is called by its name; a result of another dimension is refused.
void own_reduction() {
    const Polytope P = Polytope(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}));
    methods::polytope_reduce().add("test_square", [](const Polytope & /*P*/) {
        return Polytope(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                        Tensor({1.0, 0.0, 1.0, 0.0}));
    });
    check(P.reduce(1, "test_square").b().numel() == 4, "an own reduction runs by its name");
    methods::polytope_reduce().add("test_cut", [](const Polytope & /*P*/) {
        return Polytope(Tensor({{1.0}}), Tensor({0.5}));
    });
    check(test::raises([&] { (void)P.reduce(1, "test_cut"); }, Error::wrong_value),
          "another dimension is refused");
    check(test::raises([&] { (void)P.reduce(1, "rnd"); }, Error::wrong_value),
          "an unknown name is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    own_reduction();
    return test::finish("polytope methods");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
