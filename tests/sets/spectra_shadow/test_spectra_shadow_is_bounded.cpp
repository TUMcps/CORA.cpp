// test_spectra_shadow_is_bounded - whether a spectrahedral shadow is bounded
//
//   HAND       a disk, a box, the whole space, a half strip
//   EDGE       the empty set

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include "cora/sets/polytope/polytope.h"
#include <cmath>

using namespace cora;
using namespace cora::sets;
using test::check;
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
    check(aux_disk().is_bounded() && aux_box().is_bounded(), "bounded");
    check(!SpectraShadow::inf(2).is_bounded(), "the whole space");
    const Polytope ray(Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}), vec({1.0, 1.0, 1.0}));
    check(!SpectraShadow(ray).is_bounded(), "a half strip");
    check(!aux_disk().plus(SpectraShadow(ray)).is_bounded(), "a disk plus a half strip");
    check(SpectraShadow::empty(2).is_bounded(), "the empty set");
    ChecksScope off(false);
    check(aux_box().is_bounded(), "with checks off");
    return test::finish("spectra_shadow is_bounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
