// test_tensor_construction - Tensor construction: lists, from data, zeros, eye

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using test::check;
using test::close;
using test::throws;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void construction(const std::string &b) {
    const Tensor vector({1.0, 2.0, 3.0});
    check(vector.shape() == std::vector<int64_t>({3}), b + ": a list is a vector (n), as NumPy's");
    check(close(vector, std::vector<double>{1, 2, 3}), b + ": the vector's values");

    const Tensor matrix({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});
    check(matrix.shape() == std::vector<int64_t>({2, 3}), b + ": nested lists are rows");
    check(close(matrix, std::vector<double>{1, 2, 3, 4, 5, 6}), b + ": row-major values");

    check(close(Tensor::zeros({2, 3}), std::vector<double>(6, 0.0)), b + ": zeros");
    check(close(Tensor::eye(2), std::vector<double>{1, 0, 0, 1}), b + ": eye");
    check(close(Tensor::from_data({1, 2, 3, 4}, {2, 2}), Tensor({{1.0, 2.0}, {3.0, 4.0}})),
          b + ": from_data");

    check(throws([] { Tensor::from_data({1, 2, 3}, {2, 2}); }), b + ": data that misses the shape");
    check(throws([] { Tensor({{1.0, 2.0}, {3.0}}); }), b + ": ragged rows");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { construction(b); });
    return test::finish("tensor construction");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
