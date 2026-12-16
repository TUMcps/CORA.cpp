// test_finite_signal_finite_signal - the construction of a finite signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/finiteSignal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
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

/// A valid signal reads back; CORA's invalid arrays are refused.
void run(const std::string &b) {
    const FB s({1.2, 2.3, 3.0}, {tt, ff, tt});
    check(s.duration() == 3.0 && s.time().size() == 3 && s.value()[1] == ff, b + ": accessors");
    // an invalid input is refused
    check(test::raises([] { FB({-1, 3, 4}, {tt, ff, tt}); }, Error::wrong_input_in_constructor),
          b + ": negative");
    check(test::raises([] { FB({}, {tt}); }, Error::wrong_input_in_constructor), b + ": no time");
    check(test::raises([] { FB({1}, {}); }, Error::wrong_input_in_constructor), b + ": no value");
    check(test::raises([] { FB({1, 2, 3}, {tt, ff}); }, Error::wrong_input_in_constructor),
          b + ": lengths");
    check(test::raises([] { FB({3, 2, 1}, {tt, ff, tt}); }, Error::wrong_input_in_constructor),
          b + ": decreasing");
    check(
        test::raises([] { FB({1, 2, 2, 3}, {tt, ff, tt, ff}); }, Error::wrong_input_in_constructor),
        b + ": repeated");
    check(test::raises([] { FB({1, 2}, {tt, tt}); }, Error::wrong_input_in_constructor),
          b + ": equal neighbours");
    check(
        test::raises([] { FK({1}, {static_cast<Kleene>(4)}); }, Error::wrong_input_in_constructor),
        b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(FB({1, 2}, {tt, tt}).duration() == 2, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_finite_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
