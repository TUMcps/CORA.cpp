// test_zonotope_minnorm_torch - zonotope minnorm: gradients through torch
//
// minnorm is piecewise: the gradient follows the nearest facet, away from ties.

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
    torch::manual_seed(41);
    test::gradcheck(
        "minnorm",
        [](const Inputs &x) {
            const auto [value, point] = Zonotope(x[0], x[1]).minnorm();
            return Inputs{value, point};
        },
        test::random_zonotope_rows(2, 4));
    return test::finish("zonotope minnorm (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
