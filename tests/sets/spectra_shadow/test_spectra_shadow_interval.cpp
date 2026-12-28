// test_spectra_shadow_interval - the box around a spectrahedral shadow
//
//   HAND       a disk and a box
//   EDGE       the empty set, the whole space

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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
    const Interval I = aux_disk().interval();
    check(close(I.inf(), {0.0, 1.0}, 1e-5) && close(I.sup(), {2.0, 3.0}, 1e-5) &&
              I.inf().data()[0] <= 1e-12 && I.sup().data()[0] >= 2.0 - 1e-12,
          "the disk, not smaller than it");
    check(close(aux_box().interval().sup(), {1.0, 4.0}), "the box");
    check(SpectraShadow::empty(2).interval().representsa("emptySet"), "the empty set");
    check(std::isinf(SpectraShadow::inf(2).interval().sup().data()[1]), "the whole space");
    ChecksScope off(false);
    check(close(aux_box().interval().inf(), {0.0, 2.0}), "with checks off");
    return test::finish("spectra_shadow interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
