// test_spectra_shadow_plus - the Minkowski sum
//
//   HAND       two intervals: the points, and the bounds of the sum by a multiplier; a vector
//   ERROR      sets and vectors of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/plus.m
// CORA: contSet/@spectraShadow/private/priv_getCoeffMatrices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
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
    const SpectraShadow S = aux_line(0, 1).plus(aux_line(2, 4));
    check(test::holds(S, {1.0, 1.0}) && close(test::point(S, {1.0, 1.0}), {5.0}) &&
              !test::holds(S, {1.1, 0.0}),
          "the points");
    // the entries 1 + beta1, 1 - beta1, 1 + beta2, 1 - beta2; x = 3.5 + beta1 / 2 + beta2
    check(close(test::bound(S, {1.0}, {{1, 0.5}, {3, 1.0}}), 5.0) &&
              close(test::bound(S, {-1.0}, {{0, 0.5}, {2, 1.0}}), -2.0),
          "[2, 5]");
    check(close(aux_line(0, 1).plus(vec({3.0})).c(), {3.5}) &&
              close(plus(aux_line(0, 1), Interval(vec({1.0}), vec({2.0}))).as<SpectraShadow>().c(),
                    {2.0}),
          "a vector, and an interval by the generic entry");
    const SpectraShadow plane = SpectraShadow::inf(2);
    check(test::raises([&] { plane.plus(aux_line(0, 1)); }, Error::dimension_mismatch) &&
              test::raises([&] { plane.plus(vec({1.0})); }, Error::dimension_mismatch),
          "refused: other dimensions");
    ChecksScope off(false);
    check(aux_line(0, 1).plus(aux_line(0, 1)).num_generators() == 2, "valid with checks off");
    return test::finish("spectra_shadow plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
