// test_polytope_con_zonotope_torch - Polytope con_zonotope: gradients through torch
//
// With a given interval the result is built of products and corner choices: differentiable in the
// rows, offsets and interval, piecewise in the signs of the rows.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "polytope_gradients.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(31);
    std::vector<torch::Tensor> x = test::random_halfspaces(3, 2);
    x.push_back(-torch::rand({2}, torch::kDouble) - 1.0);
    x.push_back(torch::rand({2}, torch::kDouble) + 1.0);
    test::gradcheck(
        "con_zonotope",
        [](const Inputs &xs) {
            const ConZonotope cz =
                test::halfspaces(xs, 0).con_zonotope("exact:supportFunc", Interval(xs[2], xs[3]));
            return Inputs{cz.c(), cz.generators(), cz.A(), cz.b()};
        },
        x);
    return test::finish("polytope con_zonotope (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
