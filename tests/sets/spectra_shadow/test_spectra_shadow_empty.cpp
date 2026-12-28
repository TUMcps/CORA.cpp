// test_spectra_shadow_empty - the empty set and the whole space
//
//   HAND       no variables solve the inequality of the first, all that of the second; the whole
//   space
//              cut by an interval is the interval (CORA fails there)
//   ERROR      a negative dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/empty.m
// CORA: contSet/@spectraShadow/Inf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval [lo, hi].
SpectraShadow aux_line(double lo, double hi) {
    return SpectraShadow(Interval(vec({lo}), vec({hi})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow none = SpectraShadow::empty(2), all = SpectraShadow::inf(2);
    check(none.dim() == 2 && !test::holds(none, {0.0, 0.0}) && !test::holds(none, {5.0, -3.0}),
          "no point");
    check(all.dim() == 2 && test::holds(all, {1e6, -1e6}) && SpectraShadow::inf(0).dim() == 0,
          "every point");
    const SpectraShadow cut = SpectraShadow::inf(1).intersect(aux_line(0, 1));
    check(test::holds(cut, {0.5, 0.0, 0.5}) && !test::holds(cut, {1.5, 2.0, 1.5}),
          "cut by an interval");
    check(test::raises([] { SpectraShadow::empty(-1); }, Error::wrong_input_in_constructor) &&
              test::raises([] { SpectraShadow::inf(-1); }, Error::wrong_input_in_constructor),
          "refused: the dimension -1");
    ChecksScope off(false);
    check(SpectraShadow::empty(1).dim() == 1, "valid with checks off");
    return test::finish("spectra_shadow empty");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
