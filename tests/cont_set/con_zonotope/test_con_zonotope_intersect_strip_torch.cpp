// test_con_zonotope_intersect_strip_torch - ConZonotope intersect_strip: gradients through torch
//
// For a given gain the set is built of matrix products: differentiable in the set, the strips and
// the gain.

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
    const std::vector<torch::Tensor> A = test::random_con_zonotope_parts(3, 4, 1);
    std::vector<torch::Tensor> x = A;
    x.push_back(torch::randn({2, 3}, torch::kDouble));
    x.push_back(torch::rand({2}, torch::kDouble) + 0.5);
    x.push_back(torch::randn({2}, torch::kDouble));
    x.push_back(torch::randn({3, 2}, torch::kDouble));
    test::gradcheck(
        "intersect_strip",
        [](const Inputs &xs) {
            return test::parts(test::set(xs, 0).intersect_strip(xs[4], xs[5], xs[6], xs[7]));
        },
        x);
    return test::finish("con zonotope intersect_strip (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
