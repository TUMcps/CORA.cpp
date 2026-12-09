// test_polytope_lift_torch - Polytope lift: gradients through torch
//
// The rows keep their columns at the new positions: differentiable. The lifted set has
// halfspaces only.

// Authors:       Claude Sonnet 5.5
// Written:       07-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "polytope_gradients.h"
#include "testing.h"

#include <vector>

using namespace cora;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(61);
    Rng rng(61);
    const std::vector<torch::Tensor> H = test::random_halfspaces(4, 3);
    test::gradcheck(
        "lift", [](const Inputs &x) { return test::parts(test::halfspaces(x).lift(4, {3, 0, 2})); },
        H);
    // the new coordinates after the old (the default positions) and before them
    test::gradcheck(
        "lift (padded)",
        [](const Inputs &x) {
            const auto P = test::halfspaces(x);
            return test::parts(P.lift(5).lift(7, {2, 3, 4, 5, 6}));
        },
        H);
    return test::finish("polytope lift (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
