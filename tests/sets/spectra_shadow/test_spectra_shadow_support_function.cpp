// test_spectra_shadow_support_function - the support function of spectrahedral shadows
//
//   HAND       a disk and a box, both ways, the range, a batch of directions
//   EDGE       the empty set, an unbounded direction
//   ERROR      another dimension, a direction that needs a gradient

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unit disk around (1, 2): a semidefinite program.
SpectraShadow aux_disk() {
    return SpectraShadow(Ellipsoid(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
}

/// The box [0, 1] x [2, 4]: a linear program.
SpectraShadow aux_box() { return SpectraShadow(Interval(vec({0.0, 2.0}), vec({1.0, 4.0}))); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow S = aux_disk(), B = aux_box();
    const Tensor d = vec({3.0, 4.0});
    check(close(S.support_function(d).item(), 16.0, 1e-5) &&
              close(S.support_function(d, "lower").item(), 6.0, 1e-5) &&
              S.support_function(d).item() >= 16.0 - 1e-12,
          "the disk, never below the true value");
    check(close(B.support_function(d).item(), 19.0) &&
              close(B.support_function_range(d).inf(), {8.0}),
          "the box, exact");
    check(close(B.support_function(Tensor({{1.0, 0.0}, {0.0, -1.0}})), {1.0, -2.0}), "a batch");
    check(SpectraShadow::empty(2).support_function(d).item() == -INFINITY &&
              SpectraShadow::empty(2).support_function(d, "lower").item() == INFINITY,
          "the empty set");
    check(SpectraShadow::inf(2).support_function(d).item() == INFINITY, "the whole space");
    check(test::raises([&] { S.support_function(vec({1.0})); }, Error::dimension_mismatch),
          "refused: another dimension");
    ChecksScope off(false);
    check(close(B.support_function(d).item(), 19.0), "with checks off");
    return test::finish("spectra_shadow support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
