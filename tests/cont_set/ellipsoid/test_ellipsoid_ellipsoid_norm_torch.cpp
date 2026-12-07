// test_ellipsoid_ellipsoid_norm_torch - Ellipsoid ellipsoid_norm: gradients through torch
//
// The norm of a full-rank ellipsoid sqrt(p' Q^-1 p) is differentiable in Q, q and p away from
// the origin.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/global/tensor/tensor.h"
#include "ellipsoid_gradients.h"
#include "testing.h"

#include <vector>

using namespace cora;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(12);
    std::vector<torch::Tensor> x = test::random_ellipsoid_factors(3);
    x.push_back(torch::rand({3}, torch::kDouble) + 0.5);
    test::gradcheck(
        "ellipsoid_norm",
        [](const Inputs &xs) { return Inputs{test::ellipsoid_of(xs).ellipsoid_norm(xs[2])}; }, x);
    return test::finish("ellipsoid ellipsoid_norm (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
