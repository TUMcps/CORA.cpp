// test_interval_reshape - Interval reshape
//
// The entries in row-major order as a vector or a matrix, and the refused shapes.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/reshape.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using test::close;

/// Other shapes of the same entries.
void shapes(const std::string &b) {
    const Tensor A({{1.0, 2.0}, {3.0, 4.0}});
    const Interval M = Interval::matrix(A, A);
    check(close(M.reshape({4}).inf(), Tensor({1.0, 2.0, 3.0, 4.0})), b + ": reshape row-major");
    check(M.reshape({4}).reshape({1, 4}).elem_shape() == Shape({1, 4}), b + ": reshape to a row");
    check(test::raises([&] { M.reshape({3}); }, Error::dimension_mismatch) &&
              test::raises([&] { M.reshape({1, 1, 4}); }, Error::wrong_value),
          b + ": a shape of other entries or rank");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { shapes(b); });
    ChecksScope off(false);
    check(Interval(Tensor({1.0}), Tensor({2.0})).reshape({1, 1}).is_scalar(),
          "reshape with the checks off");
    return test::finish("interval reshape");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
