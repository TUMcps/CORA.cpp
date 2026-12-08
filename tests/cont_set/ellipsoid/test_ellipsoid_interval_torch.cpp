// test_ellipsoid_interval_torch - Ellipsoid interval: gradients through torch
//
// The bounds q -+ sqrt(diag Q): differentiable in Q and q.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "ellipsoid_gradients.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(11);
    test::gradcheck(
        "interval",
        [](const Inputs &x) {
            const Interval I = test::ellipsoid_of(x).interval();
            return Inputs{I.inf(), I.sup()};
        },
        test::random_ellipsoid_factors(3));
    return test::finish("ellipsoid interval (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
