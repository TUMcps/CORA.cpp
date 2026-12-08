// test_zonotope_cart_prod_torch - zonotope cart_prod: gradients through torch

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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The product is built of concatenations: differentiable in both operands.
void cart_prod_gradient() {
    const std::vector<torch::Tensor> A = test::random_zonotope_rows(2, 3),
                                     B = test::random_zonotope_rows(3, 2);
    test::gradcheck("cart_prod",
                    [](const Inputs &x) {
                        return test::parts(Zonotope(x[0], x[1]).cart_prod(Zonotope(x[2], x[3])));
                    },
                    {A[0], A[1], B[0], B[1]});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(33);
    cart_prod_gradient();
    return test::finish("zonotope cart_prod (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
