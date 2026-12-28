// test_spectra_shadow_center - a point of a spectrahedral shadow
//
//   HAND       a disk and a box
//   EDGE       the empty set

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/center.m
// CORA: contSet/@spectraShadow/private/priv_findFeasiblePointSpectrahedron.m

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
    for (const SpectraShadow &S : {aux_disk(), aux_box()}) {
        check(S.contains(S.center()).all(), "a point of the set");
    }
    check(std::isnan(SpectraShadow::empty(2).center().data()[0]), "the empty set");
    ChecksScope off(false);
    check(!std::isnan(aux_box().center().data()[0]), "with checks off");
    return test::finish("spectra_shadow center");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
