// test_zonotope_matrix_storage_impl - two axes are matrices, other shapes vectors

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA keeps matrix sets in classes of their own.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Vectors to matrices, to tensors and back, the entries in C order.
void shapes(const std::string &b) {
    const Zonotope V(Tensor::from_data({1, 2, 3, 4, 5, 6}, {6}),
                     Tensor::from_data({1, 0, 0, 0, 0, 2}, {1, 6}));
    const Zonotope M = with_tensor_shape(V, Shape{2, 3});
    check(M.elem_rank() == 2 && M.elem_shape() == Shape{2, 3}, b + ": two axes are matrices");
    check(close(M.center().reshape({6}), with_tensor_shape(M, Shape{6}).center()),
          b + ": in C order");
    const Zonotope back = with_tensor_shape(M, Shape{6});
    check(back.elem_rank() == 1 && close(back.center(), V.center()) &&
              close(back.generators(), V.generators()),
          b + ": vectors again");
    const Zonotope T = with_tensor_shape(M, Shape{1, 2, 3});
    check(T.elem_rank() == 1 && T.tensor_shape() == Shape{1, 2, 3}, b + ": tensors");
    check(with_tensor_shape(M, Shape{}).elem_rank() == 2, b + ": () keeps the matrices");
    if (b != "checks off") {
        check(test::raises([&] { with_tensor_shape(M, Shape{4, 2}); }, Error::dimension_mismatch),
              b + ": a shape of other entries is refused");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { shapes(b); });
    ChecksScope off(false);
    shapes("checks off");
    return test::finish("zonotope matrix_storage_impl");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
