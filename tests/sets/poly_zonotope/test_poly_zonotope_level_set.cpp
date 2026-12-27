// test_poly_zonotope_level_set - a level set around a polynomial zonotope holds it

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/levelSet.m
// PROPERTY: contSet/@polyZonotope/levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// (a1 + 0.2 a2^2, a2).
PolyZonotope bent() {
    return {vec({0.0, 0.0}),
            Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.2, 0.0}}),
            Tensor::zeros({0, 2}),
            {{1, 0}, {0, 1}, {0, 2}},
            {1, 2}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(11);
    const PolyZonotope pz = bent();
    const LevelSet ls = pz.level_set(2);
    check(ls.contains(pz.rand_point(300, rng), 1e-6).all(), "holds the set");
    check(!ls.contains(Tensor({{3.0, 3.0}}), 1e-6).all(), "is not everything");
    const PolyZonotope box{Zonotope(vec({1.0}), Tensor({{2.0}}))};
    check(box.level_set(1).contains(Tensor({{-1.0}, {3.0}}), 1e-6).all(), "an interval");
    check(test::raises([&] { pz.level_set(0); }, Error::wrong_value), "order 0");
    ChecksScope off(false);
    check(box.level_set().dim() == 1, "with the checks off");
    return test::finish("poly zonotope level set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
