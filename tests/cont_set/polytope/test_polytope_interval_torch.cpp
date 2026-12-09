// test_polytope_interval_torch - Polytope interval and interval: gradients through torch
//
// The bounds of vertices are their coordinate-wise extremes: piecewise, away from ties.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "polytope_gradients.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(31);
    const std::vector<torch::Tensor> V{torch::randn({5, 3}, torch::kDouble)};
    test::gradcheck(
        "interval",
        [](const Inputs &x) {
            const Interval I = Polytope(x[0]).interval();
            return Inputs{I.inf(), I.sup()};
        },
        V);
    test::gradcheck("box", [](const Inputs &x) { return test::parts(Polytope(x[0]).box()); }, V);
    return test::finish("polytope interval (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
