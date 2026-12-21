// test_zonotope_reduce_meth_e - Zonotope reduce_meth_e: the parallelotopes of least volume
//
// Hand case: the parallelotope of axis-aligned generators is the box. Random zonotopes: every
// parallelotope holds the zonotope, has n generators and the first is of least volume.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethE.m
// PROPERTY: contSet/@zonotope/private/priv_reduceMethE.m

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
        const Zonotope Z =
            Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.1, 0.0}, {0.0, 0.1}}));
        const std::vector<Zonotope> R = Z.reduce_meth_e(1);
        check(R.size() == 1 &&
                  close(R[0].generators().abs().sum(-2, true), Tensor({{1.1, 1.1}}), 1e-12),
              b + ": the box of the axes");
        check(test::raises([&] { Z.reduce_meth_e(0); }, Error::wrong_value), b + ": intersections");
        // a batch of zonotopes is refused
        const Zonotope batch(
            Tensor::from_data({0.0, 0.0, 1.0, 1.0}, {2, 2}),
            Tensor::from_data({1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0}, {2, 2, 2}));
        check(test::raises([&] { batch.reduce_meth_e(1); }, Error::not_supported), b + ": a batch");
        // fewer nonzero generators than dimensions
        const Zonotope flat(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}}));
        check(test::raises([&] { flat.reduce_meth_e(1); }, Error::degenerate_set),
              b + ": degenerate");
        // more parallelotopes than the generators form
        check(test::raises([&] { Z.reduce_meth_e(50); }, Error::wrong_value),
              b + ": too many parallelotopes");
        // the stated property on random zonotopes
        Rng rng(2026);
        for (int k = 0; k < 10; ++k) {
            const Zonotope Y = Zonotope::generate_random(rng, 3, std::nullopt, 9);
            const std::vector<Zonotope> P = Y.reduce_meth_e(3);
            check(P.size() == 3, b + ": the number of parallelotopes");
            for (const Zonotope &p : P) {
                check(test::encloses(rng, Y, p) && p.nr_generators() == 3 &&
                          close(p.center(), Y.center()),
                      b + ": a parallelotope holds the zonotope");
            }
            check(P[0].volume().item() <= P[1].volume().item() * (1 + 1e-9) &&
                      P[1].volume().item() <= P[2].volume().item() * (1 + 1e-9),
                  b + ": by volume");
        }
    });
    ChecksScope off(false);
    const Zonotope Z(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}));
    check(Z.reduce_meth_e(1).size() == 1, "reduce_meth_e: valid with the checks off");
    return test::finish("zonotope reduce_meth_e");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
