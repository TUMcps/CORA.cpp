// test_polytope_center_torch - Polytope center: gradients through torch
//
// The mean of the extreme vertices: the choice of the vertices carries no gradient, the mean is
// differentiable in them.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/polytope_testing.h"
#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/global/backend/torch.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"


using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(31);
    Rng rng(31);
    const Tensor sphere = test::sphere_points(rng, 3, 6);
    test::gradcheck("center", [](const Inputs &x) { return Inputs{Polytope(x[0]).center("avg")}; },
                    {to_torch(sphere)});
    return test::finish("polytope center (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
