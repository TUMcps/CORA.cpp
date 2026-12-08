// test_zonotope_box_torch - zonotope box: gradients through torch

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

/// The generators of the box are the row sums of |G|: piecewise in G, away from zero.
void box_gradient() {
    const std::vector<torch::Tensor> Z = test::random_zonotope_rows(3, 4);
    test::gradcheck(
        "box", [](const Inputs &x) { return test::parts(Zonotope(x[0], x[1]).box()); }, Z);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(32);
    box_gradient();
    return test::finish("zonotope box (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
