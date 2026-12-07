// test_zonotope_compact_torch - zonotope compact: gradients through torch

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zonotope_gradients.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::Inputs;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The choice of generators is made on detached values: the gradient flows to the ones that stay.
void compact_gradient() {
    // differences step by 1e-6: tol 1e-3 drops the tiny generator and merges the antiparallel one
    const double tol = 1e-3;
    std::vector<torch::Tensor> Z = test::random_zonotope_rows(3, 5);
    Z[1].index_put_({2}, 1e-9);
    Z[1].index_put_({4}, -2 * Z[1].index({0}));
    for (const std::string method : {"zeros", "all"}) {
        test::gradcheck(
            "compact " + method,
            [&](const Inputs &x) { return test::parts(Zonotope(x[0], x[1]).compact(method, tol)); },
            Z);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(38);
    compact_gradient();
    return test::finish("zonotope compact (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
