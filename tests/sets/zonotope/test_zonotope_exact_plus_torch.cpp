// test_zonotope_exact_plus_torch - zonotope exact_plus: gradients through torch
//
// exact_plus is differentiable: sums and copies of the inputs.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zonotope_gradients.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(37);
    const std::vector<torch::Tensor> Z = test::random_zonotope_rows(3, 4),
                                     Z2 = test::random_zonotope_rows(3, 2);
    test::gradcheck("exact_plus",
                    [](const Inputs &x) {
                        return test::parts(Zonotope(x[0], x[1]).exact_plus(Zonotope(x[2], x[3])));
                    },
                    {Z[0], Z[1], Z2[0], Z2[1]});
    return test::finish("zonotope exact_plus (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
