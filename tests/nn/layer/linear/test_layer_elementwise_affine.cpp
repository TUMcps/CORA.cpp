// test_layer_elementwise_affine - the element-wise affine layer: scale .* x + offset
//
// The layer maps each entry by its scale and offset, a scale or an offset of one entry for all;
// a scale of the wrong length is refused.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnElementwiseAffineLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/elementwise_affine.h"
#include "cora/nn/layer/linear/identity.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The layer's map of the rows x, with its bias.
Tensor aux_apply(const Layer &layer, const Tensor &x) { return layer.rows(x) + layer.b; }

void elementwise(const std::string &b) {
    const Layer id = Identity(3);
    const Tensor x({{1.0, -2.0, 3.0}});
    check(test::close(aux_apply(id, x), std::vector<double>{1.0, -2.0, 3.0}), b + ": identity");
    const Layer ea = ElementwiseAffine(Tensor({2.0, -1.0, 0.5}), Tensor({1.0}), 3);
    check(test::close(aux_apply(ea, x), std::vector<double>{3.0, 3.0, 2.5}),
          b + ": scale .* x + offset, the offset one entry");
    const Layer sc = ElementwiseAffine(Tensor({3.0}), Tensor({0.0, 1.0, 2.0}), 3);
    check(test::close(aux_apply(sc, x), std::vector<double>{3.0, -5.0, 11.0}),
          b + ": the scale one entry");
    check(test::raises([] { ElementwiseAffine(Tensor({1.0, 2.0}), Tensor({0.0}), 3); },
                       Error::wrong_input_in_constructor),
          b + ": scale of the wrong length");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(ElementwiseAffine(Tensor({1.0}), Tensor({0.0}), 2).outputs() == 2,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { elementwise(b); });
    return test::finish("ElementwiseAffine layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
