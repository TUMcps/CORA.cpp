// test_polytope_intersect_torch - Polytope intersect: gradients through torch
//
// The rows of both sets stack: differentiable in both operands.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/global/tensor/tensor.h"
#include "polytope_gradients.h"
#include "testing.h"

#include <vector>

using namespace cora;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(31);
    std::vector<torch::Tensor> x = test::random_halfspaces(3, 2);
    const std::vector<torch::Tensor> B = test::random_halfspaces(2, 2);
    x.insert(x.end(), B.begin(), B.end());
    test::gradcheck(
        "intersect",
        [](const Inputs &xs) {
            return test::parts(test::halfspaces(xs, 0).intersect(test::halfspaces(xs, 2)));
        },
        x);
    return test::finish("polytope intersect (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
