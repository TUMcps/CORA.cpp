// test_con_zonotope_plus_torch - ConZonotope plus: gradients through torch
//
// The sum is built of concatenations and additions: differentiable in both operands.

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
    const std::vector<torch::Tensor> A = test::random_con_zonotope_parts(2, 3, 1),
                                     B = test::random_con_zonotope_parts(2, 2, 1);
    std::vector<torch::Tensor> x = A;
    x.insert(x.end(), B.begin(), B.end());
    test::gradcheck(
        "plus",
        [](const Inputs &xs) { return test::parts(test::set(xs, 0).plus(test::set(xs, 4))); }, x);
    return test::finish("con zonotope plus (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
