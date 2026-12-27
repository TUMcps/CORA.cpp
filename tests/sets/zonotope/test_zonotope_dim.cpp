// test_zonotope_dim - the number of rows and columns of the elements of a zonotope
//
// A matrix set, a vector, a set without rows and the refused input.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/dim.m
// CORA: matrixSet/@matZonotope/size.m
// CORA: matrixSet/@matZonotope/isempty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The 2 x 3 matrix zonotope with center 0 and two generators.
Zonotope aux_zonotope() {
    return Zonotope::matrix(
        Tensor::zeros({2, 3}),
        Tensor::from_data({1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1}, Shape{2, 2, 3}));
}

/// Rows and columns.
void aux_sizes() {
    const Zonotope Z = aux_zonotope();
    check(Z.dim(1) == 2 && Z.dim(2) == 3 && Z.dim() == 6 && Z.elem_shape() == Shape{2, 3},
          "matrix zonotope: rows and columns");
    const Zonotope v(Tensor({1.0, 2.0}), Tensor({{1.0, 0.0}}));
    check(v.dim(1) == 2 && v.dim(2) == 1, "a vector is a column");
    const Zonotope none = Zonotope::matrix(Tensor::zeros({0, 3}), Tensor::zeros({0, 0, 3}));
    check(none.dim(1) == 0 && none.dim(2) == 3, "no rows");
    check(raises([&] { Z.dim(0); }, Error::wrong_value), "dim(0)");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_sizes(); });
    ChecksScope off(false);
    check(aux_zonotope().dim(1) == 2, "the same with the checks off");
    return test::finish("zonotope dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
