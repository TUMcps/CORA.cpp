// test_zonotope_project_high_dim_torch - zonotope project_high_dim: gradients through torch
//
// project_high_dim places the rows of the center and the generators: differentiable.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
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
    torch::manual_seed(52);
    test::gradcheck(
        "project_high_dim",
        [](const Inputs &x) {
            return test::parts(Zonotope(x[0], x[1]).project_high_dim(5, {3, 0, 4}));
        },
        test::random_zonotope_rows(3, 4));
    return test::finish("zonotope project_high_dim (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
