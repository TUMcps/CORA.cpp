// test_zonotope_generator_length_torch - zonotope generator_length: gradients through torch
//
// generator_length is differentiable away from zero generators.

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
    torch::manual_seed(38);
    test::gradcheck(
        "generator_length",
        [](const Inputs &x) { return Inputs{Zonotope(x[0], x[1]).generator_length()}; },
        test::random_zonotope_rows(3, 4));
    return test::finish("zonotope generator_length (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
