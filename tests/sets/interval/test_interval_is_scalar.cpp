// test_interval_is_scalar - whether an interval is a single entry
//
// Vectors, a matrix, a single entry and no entry.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/isscalar.m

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
        check(!I.is_scalar() && !M.is_scalar() && I.take({0}).is_scalar(), b + ": is_scalar");
    });
    ChecksScope off(false);
    check(Interval(Tensor({1.0}), Tensor({2.0})).is_scalar(), "checks off");
    return test::finish("interval is_scalar");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
