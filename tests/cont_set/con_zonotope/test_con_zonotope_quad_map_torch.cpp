// test_con_zonotope_quad_map_torch - ConZonotope quad_map: gradients through torch
//
// The enclosure is built of products and sums: differentiable in the set and in Q. A set with
// constraints is rescaled first by bounds from the host, so the check uses one without.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_gradients.h"
#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <vector>

using namespace cora;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(34);
    std::vector<torch::Tensor> x = test::random_con_zonotope_parts(2, 3, 0);
    x.push_back(torch::randn({2, 2}, torch::kDouble));
    x.push_back(torch::randn({2, 2}, torch::kDouble));
    test::gradcheck(
        "quad_map",
        [](const Inputs &xs) { return test::parts(test::set(xs, 0).quad_map({xs[4], xs[5]})); }, x);
    return test::finish("con zonotope quad_map (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
