// test_polytope_support_function_torch - Polytope support_function: gradients through torch
//
// The largest dot product of the vertices: piecewise in the direction and the vertices, away from
// ties.

// Authors:       Claude Sonnet 5.5
// Written:       07-November-2026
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
    torch::manual_seed(61);
    Rng rng(61);
    const Tensor V = test::sphere_points(rng, 3, 6);
    const torch::Tensor d = torch::randn({3}, torch::kDouble);
    test::gradcheck("support_function (vertices)",
                    [](const Inputs &x) { return Inputs{Polytope(x[0]).support_function(x[1])}; },
                    {to_torch(V), d});
    return test::finish("polytope support_function (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
