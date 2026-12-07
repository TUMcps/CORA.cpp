// test_zono_bundle_intersect_torch - ZonoBundle::intersect: gradients through torch
//
// The result lists the members of both sets: differentiable in every one.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zono_bundle_gradients.h"

using namespace cora;
using namespace cora::sets;
using test::Inputs;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The gradient of every part of the intersection of a bundle with a bundle and a zonotope.
void intersect_gradient() {
    test::gradcheck(
        "intersect",
        [](const Inputs &x) {
            const ZonoBundle R = test::bundle(x, 0, 2).intersect(test::bundle(x, 4, 1));
            return test::parts(R.intersect(Zonotope(x[6].squeeze(-1), x[7].matrix_transpose())));
        },
        test::joined(test::random_bundle_parts(2, 2, 3), test::random_bundle_parts(2, 2, 3)));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(52);
    intersect_gradient();
    return test::finish("zono_bundle intersect (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
