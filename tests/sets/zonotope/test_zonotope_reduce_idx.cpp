// test_zonotope_reduce_idx - Zonotope reduce_idx: the generators with given indices become a box
//
// Hand case: the generators 0 and 2 are replaced by their box, the others stay in order. An empty
// list and an index out of range. The result holds the zonotope on random zonotopes.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/private/priv_reduceIdx.m
// PROPERTY: contSet/@zonotope/private/priv_reduceIdx.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "reduce_testing.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Zonotope Z(Tensor({1.0, 1.0}), Tensor({{1.0, -2.0}, {3.0, 4.0}, {5.0, 6.0}}));
        const Zonotope R = Z.reduce_idx({0, 2});
        check(close(R.generators(), Tensor({{3.0, 4.0}, {6.0, 0.0}, {0.0, 8.0}}), 1e-12),
              b + ": the box of the listed generators, last");
        check(close(R.center(), Z.center()), b + ": the center stays");
        check(close(Z.reduce_idx({}).generators(), Z.generators()), b + ": nothing listed");
        check(test::raises([&] { Z.reduce_idx({3}); }, Error::wrong_value), b + ": index");
        // the stated property on random zonotopes
        Rng rng(2026);
        for (int k = 0; k < 20; ++k) {
            const Zonotope Y = Zonotope::generate_random(rng, 3, std::nullopt, 8);
            check(test::encloses(rng, Y, Y.reduce_idx({1, 4, 6})), b + ": holds the zonotope");
            check(Y.reduce_idx({1, 4, 6}).nr_generators() == 8, b + ": the generators");
        }
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_idx({0}).nr_generators() == 2,
          "reduce_idx: valid with the checks off");
    return test::finish("zonotope reduce_idx");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
