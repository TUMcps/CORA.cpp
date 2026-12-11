// test_zonotope_norm_torch - zonotope norm: gradients through torch
//
// norm is piecewise: the gradient follows the entry that attains the largest magnitude.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zonotope_gradients.h"

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(40);
    for (const Tensor::Norm type : {Tensor::Norm::one, Tensor::Norm::two}) {
        test::gradcheck(
            "norm", [type](const Inputs &x) { return Inputs{Zonotope(x[0], x[1]).norm(type)}; },
            test::random_zonotope_rows(3, 4));
    }
    return test::finish("zonotope norm (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
