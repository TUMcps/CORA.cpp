// test_zonotope_mink_diff_torch - zonotope mink_diff: gradients through torch
//
// The aligned "exact" carries gradients; the methods with a linear program refuse them.

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"
#include "zonotope_gradients.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(44);
    const std::vector<torch::Tensor> M = test::random_zonotope_rows(3, 3);
    const torch::Tensor c = torch::zeros({3}, torch::kDouble);
    // aligned generators, also after a perturbation
    test::gradcheck("mink_diff exact, aligned",
                    [](const Inputs &x) {
                        return test::parts(
                            Zonotope(x[0], x[1]).mink_diff(Zonotope(x[2], x[1] * 0.3), "exact"));
                    },
                    {M[0], M[1], c});
    // the linear program: an error instead of a gradient without its factors
    const torch::Tensor G = torch::diag(torch::rand({3}, torch::kDouble) + 0.1) * 0.3;
    for (const bool gradient : {false, true}) {
        const Tensor Gm = from_torch(M[1].detach().clone().requires_grad_(gradient));
        const Zonotope Z(from_torch(M[0].detach()), Gm), S(from_torch(c), from_torch(G));
        test::check(test::raises([&] { (void)Z.mink_diff(S); }, Error::not_supported) == gradient,
                    "mink_diff inner refuses a gradient, and only that");
    }
    return test::finish("zonotope mink_diff (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
