// test_interval_assign - Interval assign
//
// Entries of a copy replaced by those of another interval, and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/subsasgn.m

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

/// Replaced entries.
void assigned(const std::string &b) {
    const Interval I(Tensor({1.0, 2.0, 3.0}), Tensor({4.0, 5.0, 6.0}));
    const Interval K = I.assign({1}, Interval(Tensor({0.0}), Tensor({9.0})));
    check(close(K.inf(), Tensor({1.0, 0.0, 3.0})) && close(K.sup(), Tensor({4.0, 9.0, 6.0})) &&
              close(I.inf(), Tensor({1.0, 2.0, 3.0})),
          b + ": assign replaces in a copy");
    check(test::raises([&] { I.assign({0}, I); }, Error::dimension_mismatch) &&
              test::raises([&] { I.assign({0, 0}, I.take({0, 1})); }, Error::wrong_value),
          b + ": values of another size, a repeated index");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { assigned(b); });
    ChecksScope off(false);
    const Interval I(Tensor({1.0}), Tensor({2.0}));
    check(I.assign({0}, I).is_scalar(), "assign with the checks off");
    return test::finish("interval assign");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
