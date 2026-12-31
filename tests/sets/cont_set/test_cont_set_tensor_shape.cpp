// test_cont_set_tensor_shape - the shape of the elements: shape, shaped, flattened, broadcasting

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape is set, inherited and taken away; vectors have none.
void shape_of_a_set(const std::string &b) {
    const Zonotope V(Tensor::zeros({12}), Tensor::zeros({2, 12}));
    check(V.tensor_shape().empty(), b + ": vectors have no shape");
    check(with_tensor_shape(V, Shape{12}).tensor_shape().empty(), b + ": (n) is a vector");
    const Zonotope S = with_tensor_shape(V, Shape{2, 3, 2});
    check(S.tensor_shape() == Shape({2, 3, 2}) && S.dim() == 12, b + ": the set keeps n");
    check(with_shape_of(V, S).tensor_shape() == S.tensor_shape(), b + ": the shape of another");
    const Zonotope W(Tensor::zeros({5}), Tensor::zeros({1, 5}));
    check(with_shape_of(W, S).tensor_shape().empty(), b + ": not for another number of entries");
    check(with_tensor_shape(S, Shape{}).tensor_shape().empty(), b + ": () takes it away");
    check(test::raises([&] { with_tensor_shape(V, Shape{5, 2}); }, Error::dimension_mismatch,
                       "entries"),
          b + ": a shape of another number of entries is refused");
}

/// shaped gives the axes, flattened takes them, a tensor of another shape stays.
void shaped_and_flattened(const std::string &b) {
    const Zonotope V(Tensor::zeros({12}), Tensor::zeros({2, 12}));
    const Zonotope S = with_tensor_shape(V, Shape{2, 3, 2});
    const Tensor x = Tensor::zeros({4, 12});
    check(S.shaped(x).shape() == std::vector<int64_t>({4, 2, 3, 2}), b + ": shaped");
    check(S.flattened(S.shaped(x)).shape() == x.shape(), b + ": flattened");
    check(S.flattened(x).shape() == x.shape(), b + ": vectors stay");
    check(V.shaped(x).shape() == x.shape(), b + ": no shape, no axes");
}

/// One number per channel, a shaped point, a vector and a number.
void broadcast_operands(const std::string &b) {
    const Zonotope V(Tensor::zeros({12}), Tensor::zeros({2, 12}));
    const Zonotope S = with_tensor_shape(V, Shape{2, 3, 2});
    const Tensor channel = Tensor::from_data({1.0, 2.0}, {2, 1, 1});
    check(close(S.broadcast_operand(channel),
                std::vector<double>{1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2}),
          b + ": one number per channel");
    check(S.broadcast_operand(Tensor::zeros({2, 3, 2})).shape() == std::vector<int64_t>({12}),
          b + ": a point of the shape");
    check(S.broadcast_operand(Tensor::zeros({12})).shape() == std::vector<int64_t>({12}),
          b + ": a vector");
    check(S.broadcast_operand(Tensor::from_data({3.0}, {1})).numel() == 1, b + ": one number");
    check(S.broadcast_operand(Tensor::zeros({3, 1, 1})).shape() == std::vector<int64_t>({3, 1, 1}),
          b + ": what does not broadcast is left for the operation to refuse");
}

/// With the checks off the result is the same.
void checks_switch() {
    const Zonotope V(Tensor::zeros({4}), Tensor::zeros({1, 4}));
    ChecksScope off(false);
    const Zonotope S = with_tensor_shape(V, Shape{1, 2, 2});
    check(S.tensor_shape() == Shape({1, 2, 2}) &&
              S.broadcast_operand(Tensor::zeros({1, 1, 1})).numel() == 1,
          "tensor_shape: checks off");
}

/// The sum of two shapes broadcasts, a generator stays one; two shapes that do not are refused.
void broadcast_shapes(const std::string &b) {
    const Zonotope S =
        Zonotope::tensor(Tensor::zeros({2, 3, 2}), Tensor::zeros({1, 2, 3, 2}), Shape{2, 3, 2});
    const Zonotope T =
        Zonotope::tensor(Tensor::from_data({1.0, 2.0}, {2, 1, 1}),
                         Tensor::from_data({3.0, 4.0}, {1, 2, 1, 1}), Shape{2, 1, 1});
    const Zonotope sum = S.plus(T), other = T.plus(S);
    check(sum.tensor_shape() == Shape({2, 3, 2}) && other.tensor_shape() == sum.tensor_shape(),
          b + ": the shape of both");
    check(sum.nr_generators() == 2, b + ": a generator stays one");
    check(close(sum.center(), std::vector<double>{1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2}),
          b + ": the center");
    const Zonotope wrong =
        Zonotope::tensor(Tensor::zeros({3, 1, 1}), Tensor::zeros({1, 3, 1, 1}), Shape{3, 1, 1});
    check(test::raises([&] { S.plus(wrong); }, Error::dimension_mismatch, "broadcast"),
          b + ": shapes that do not broadcast");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        shape_of_a_set(b);
        shaped_and_flattened(b);
        broadcast_operands(b);
        broadcast_shapes(b);
    });
    checks_switch();
    return test::finish("cont_set tensor_shape");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
