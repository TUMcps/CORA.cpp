// test_layer_avg_pool2d - the average-pool layer: the mean of each window
//
// One channel and two channels, with the stride of the pool and a stride of one; an empty window is
// refused.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnAvgPool2DLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/avg_pool2d.h"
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

void pooling(const std::string &b) {
    // one channel, 2 x 4 image, 2 x 2 windows: the means of the left and the right square
    const Layer avg = AvgPool2d({2, 2}, {1, 2, 4});
    const Tensor x({{1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0}});
    check(test::close(aux_apply(avg, x), std::vector<double>{2.5, 6.5}), b + ": the window means");
    // two channels with a stride of one
    const Layer two = AvgPool2d({1, 2}, {2, 1, 3}, {1, 1});
    check(two.outputs() == 4, b + ": the output size");
    check(test::close(aux_apply(two, Tensor({{1.0, 3.0, 5.0, 0.0, 2.0, 4.0}})),
                      std::vector<double>{2.0, 4.0, 1.0, 3.0}),
          b + ": channels stay apart");
    check(test::raises([] { AvgPool2d({0, 2}, {1, 2, 4}); }, Error::wrong_input_in_constructor),
          b + ": an empty window");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(AvgPool2d({1, 1}, {1, 1, 2}).outputs() == 2, b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { pooling(b); });
    return test::finish("AvgPool2d layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
