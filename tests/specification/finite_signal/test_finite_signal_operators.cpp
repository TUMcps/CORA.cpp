// test_finite_signal_operators - the operators of finite signals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the test of members that CORA keeps private or has no file for

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "specification/finite_signal/finite_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using FB = FiniteSignal<bool>;
using FK = FiniteSignal<Kleene>;
const bool tt = true, ff = false;

/// &, | and ~ are and_, or_ and not_.
void run(const std::string &b) {
    const FB x({1, 2, 3}, {tt, ff, tt}), y({1.5, 3}, {ff, tt});
    check(fin_test::is(x & y, (x.and_(y)).time(), x.and_(y).value()) &&
              fin_test::is(x | y, x.or_(y).time(), x.or_(y).value()) &&
              fin_test::is(~x, x.not_().time(), x.not_().value()),
          b + ": operators");
    // an invalid input is refused (the operand)
    check(test::raises([&x] { return x | FB({}, {}); }, Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(fin_test::is(~~x, x.time(), x.value()), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_operators");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
