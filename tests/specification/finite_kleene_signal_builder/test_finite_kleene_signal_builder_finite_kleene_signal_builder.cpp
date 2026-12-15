// test_finite_kleene_signal_builder_finite_kleene_signal_builder - the construction of a builder

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/finiteKleeneSignalBuilder.m:finiteKleeneSignalBuilder

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using FKSB = FiniteKleeneSignalBuilder;
const Kleene tt = Kleene::true_, uu = Kleene::unknown, ff = Kleene::false_;

/// Whether a Kleene signal has these cell ends and values.
bool is(const FiniteSignal<Kleene> &s, const std::vector<double> &t, const std::vector<Kleene> &v) {
    return s.time() == t && s.value() == v;
}

/// CORA's three builders of duration 10.
void cora_cases(const std::string &b) {
    FKSB b1(10), b2(10), b3(10);
    b1.set_possibly_true(StlInterval(0, 5));
    b1.set_possibly_false(StlInterval(3, 7));
    b1.set_possibly_true(StlInterval(7, 9));
    b1.set_possibly_true(StlInterval(8, 10));
    b1.set_possibly_false(StlInterval(9, 10));
    check(is(b1.kleene_signal(), {3, 5, 7, 9, 10}, {tt, uu, ff, tt, uu}), b + ": 1");
    b2.set_possibly_true(StlInterval(0, 10));
    b2.set_possibly_false(StlInterval(0, 10));
    check(is(b2.kleene_signal(), {10}, {uu}), b + ": 2");
    b3.set_possibly_false(StlInterval(0, 2));
    b3.set_possibly_true(StlInterval(2, 4));
    b3.set_possibly_true(StlInterval(4, 6));
    b3.set_possibly_false(StlInterval(6, 8));
    b3.set_possibly_true(StlInterval(8, 10));
    check(is(b3.kleene_signal(), {2, 6, 8, 10}, {ff, tt, ff, tt}), b + ": 3");
}

/// Both signals start false; a negative duration is refused.
void run(const std::string &b) {
    const FKSB s(4);
    check(s.possibly_true_signal().duration() == 4 && !s.possibly_true_signal().at(2) &&
              !s.possibly_false_signal().at(4),
          b + ": empty");
    check(is(s.kleene_signal(), {4}, {uu}), b + ": unknown everywhere");
    cora_cases(b);
    // an invalid input is refused
    check(test::raises([] { FKSB(-1); }, Error::wrong_input_in_constructor),
          b + ": a negative duration");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(FKSB(0).possibly_true_signal().duration() == 0, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_kleene_signal_builder_finite_kleene_signal_builder");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
