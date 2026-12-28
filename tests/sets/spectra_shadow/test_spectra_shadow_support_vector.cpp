// test_spectra_shadow_support_vector - the points where d'x is largest
//
//   HAND       a disk and a box
//   EDGE       the empty set, an unbounded direction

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
#include "cora/sets/cont_set/cont_set.h"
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
    const SupportVector s = aux_disk().support_vector(vec({0.0, 2.0}));
    check(close(s.x, {1.0, 3.0}, 1e-4) && close(s.value.item(), 6.0, 1e-5), "the disk");
    check(close(aux_box().support_vector(vec({1.0, 1.0}), "lower").x, {0.0, 2.0}), "the box");
    check(std::isnan(SpectraShadow::empty(2).support_vector(vec({1.0, 0.0})).x.data()[0]),
          "the empty set has no point");
    check(std::isinf(SpectraShadow::inf(2).support_vector(vec({1.0, 0.0})).x.data()[0]),
          "unbounded: no point");
    check(test::raises([&] { aux_disk().support_vector(vec({1.0})); }, Error::dimension_mismatch),
          "refused: another dimension");
    ChecksScope off(false);
    check(close(aux_box().support_vector(vec({1.0, 1.0})).x, {1.0, 4.0}), "with checks off");
    return test::finish("spectra_shadow support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
