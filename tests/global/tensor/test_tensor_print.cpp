// test_tensor_print - the text of a tensor: its shape, then its values row by row

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA prints a matrix by MATLAB's display; the tensor has a text of its own.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <sstream>
#include <string>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The text that operator<< writes.
std::string text_of(const Tensor &t) {
    std::ostringstream out;
    out << t;
    return out.str();
}

/// A matrix is written row by row, a vector as one row, a scalar as one entry.
void writes_the_shape_and_the_rows(const std::string &b) {
    check(text_of(Tensor({{1.0, 2.0}, {3.0, 4.0}})) == "Tensor(shape (2, 2))\n  1 2\n  3 4\n",
          b + ": a matrix");
    check(text_of(test::vec({1.5, -2.0, 0.0})) == "Tensor(shape (3))\n  1.5 -2 0\n",
          b + ": a vector");
    check(text_of(Tensor::from_data({7.0}, {})) == "Tensor(shape ())\n  7\n", b + ": a scalar");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { writes_the_shape_and_the_rows(b); });
    return test::finish("tensor print");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
