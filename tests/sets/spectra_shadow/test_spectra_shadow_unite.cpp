// test_spectra_shadow_unite - the hull of the union
//
//   STATED PROPERTY  unite is convex_hull, as CORA's or
//   ERROR      a set of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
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
    const SpectraShadow a = aux_line(0, 1), b = aux_line(2, 3);
    check(close(a.unite(b).A(), a.convex_hull(b).A()), "the hull");
    check(test::raises([&] { a.unite(SpectraShadow::inf(2)); }, Error::dimension_mismatch),
          "refused: another dimension");
    ChecksScope off(false);
    check(a.unite(b).dim() == 1, "valid with checks off");
    return test::finish("spectra_shadow unite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
