// test_interval_take - Interval take
//
// Hand-checked entries of vectors, rows and columns of matrices, and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/subsref.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using test::close;

/// Entries of a vector and of a matrix.
void entries(const std::string &b) {
    const Interval I(Tensor({1.0, 2.0, 3.0}), Tensor({4.0, 5.0, 6.0}));
    const Interval J = I.take({2, 0, 2});
    check(close(J.inf(), Tensor({3.0, 1.0, 3.0})) && close(J.sup(), Tensor({6.0, 4.0, 6.0})),
          b + ": take");
    check(I.take({}).inf().size(-1) == 0, b + ": take nothing");
    // rows and columns of a matrix
    const Tensor M({{1.0, 2.0}, {3.0, 4.0}});
    const Interval N = Interval::matrix(M, M);
    check(close(N.take({1}, -2).inf(), Tensor({{3.0, 4.0}})) &&
              close(N.take({1}).inf(), Tensor({{2.0}, {4.0}})),
          b + ": take rows and columns");
    check(test::raises([&] { I.take({3}); }, Error::wrong_value) &&
              test::raises([&] { I.take({0}, -2); }, Error::wrong_value),
          b + ": an index or axis outside");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { entries(b); });
    ChecksScope off(false);
    check(Interval(Tensor({1.0}), Tensor({2.0})).take({0}).inf().size(-1) == 1,
          "take with the checks off");
    return test::finish("interval take");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
