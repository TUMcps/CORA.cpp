// test_zonotope_lift_torch - zonotope lift: gradients through torch
//
// lift is a permutation of the rows: differentiable.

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
    torch::manual_seed(39);
    test::gradcheck(
        "lift",
        [](const Inputs &x) { return test::parts(Zonotope(x[0], x[1]).lift(3, {2, 0, 1})); },
        test::random_zonotope_rows(3, 4));
    return test::finish("zonotope lift (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
