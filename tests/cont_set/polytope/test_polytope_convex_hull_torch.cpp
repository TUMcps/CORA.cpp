// test_polytope_convex_hull_torch - Polytope convex_hull: gradients through torch
//
// The extreme vertices are chosen without gradient; the result takes them from the operands.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/polytope_testing.h"
#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/global/backend/torch.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "polytope_gradients.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(31);
    Rng rng(31);
    const Tensor first = test::sphere_points(rng, 2, 5);
    const Tensor second = test::sphere_points(rng, 2, 5, 2.0);
    test::gradcheck(
        "convex_hull",
        [](const Inputs &x) { return test::parts(Polytope(x[0]).convex_hull(Polytope(x[1]))); },
        {to_torch(first), to_torch(second)});
    test::gradcheck("convex_hull, point",
                    [](const Inputs &x) { return test::parts(Polytope(x[0]).convex_hull(x[1])); },
                    {to_torch(first), to_torch(Tensor::from_data({3.0, 3.0}, {2}))});
    return test::finish("polytope convex_hull (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
