// test_zonotope_reshape - a matrix zonotope with its entries in another shape
//
// Column by column by hand, the stacked set unchanged, and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/reshape.m
// PROPERTY: matrixSet/@matZonotope/reshape.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries are read and written column by column.
void aux_reshapes(const Zonotope &Z) {
    const Zonotope R = Z.reshape(3, 2);
    check(R.elem_shape() == Shape{3, 2} &&
              close(R.stacked().generators(), Z.stacked().generators()),
          "reshape keeps the stacked entries");
    check(close(R.reshape(2, 3).center(), Z.center()), "back and forth");
    check(raises([&] { Z.reshape(4, 2); }, Error::dimension_mismatch), "reshape: entries");
    check(raises([] { Zonotope(Tensor({1.0}), Tensor({{1.0}})).reshape(1, 1); },
                 Error::not_supported),
          "reshape: a vector zonotope");
}

/// A random set.
void aux_random() {
    Rng rng(9);
    std::vector<double> c(6), g(12);
    rng.uniform(c.data(), c.size(), -1.0, 1.0);
    rng.uniform(g.data(), g.size(), -1.0, 1.0);
    aux_reshapes(
        Zonotope::matrix(Tensor::from_data(c, Shape{2, 3}), Tensor::from_data(g, Shape{2, 2, 3})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_random(); });
    ChecksScope off(false);
    check(Zonotope::matrix(Tensor::zeros({2, 2}), Tensor::zeros({0, 2, 2})).reshape(4, 1).dim(1) ==
              4,
          "the same with the checks off");
    return test::finish("zonotope reshape");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
