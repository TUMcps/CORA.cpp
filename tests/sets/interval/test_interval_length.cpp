// test_interval_length - the largest size of the elements of an interval
//
// Vectors, a matrix, a single entry and no entry.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/length.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Interval I(Tensor({1.0, 2.0, 3.0}), Tensor({4.0, 5.0, 6.0}));
        const Tensor A({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});
        const Interval M = Interval::matrix(A, A);
        check(I.length() == 3 && M.length() == 3 && I.take({}).length() == 0, b + ": length");
    });
    ChecksScope off(false);
    check(Interval(Tensor({1.0}), Tensor({2.0})).length() == 1, "checks off");
    return test::finish("interval length");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
