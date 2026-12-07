// test_zonotope_is_bounded - zonotope is_bounded: always true

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        cora::Rng rng(1);
        check(Zonotope::generate_random(rng, 3, std::nullopt, 5).is_bounded(),
              b + ": a random zonotope");
        check(Zonotope(vec({1.0, 2.0}), Tensor::zeros({0, 2})).is_bounded(), b + ": a point");
        check(Zonotope::stack({Zonotope::generate_random(rng, 2, std::nullopt, 3)}).is_bounded(),
              b + ": a batch");
    });
    const Zonotope Z(vec({0.0}), Tensor({{1.0}}));
    ChecksScope off(false);
    check(Z.is_bounded(), "is_bounded: checks off");
    return test::finish("zonotope is_bounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
