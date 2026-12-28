// test_spectra_shadow_contains - whether a spectrahedral shadow holds points and sets
//
//   HAND       a disk and a box: points inside, outside and on the boundary; sets by both methods
//   EDGE       the empty set, unbounded sets
//   ERROR      another dimension, a method, a set with curved sides

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include <cmath>
#include <vector>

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
    const SpectraShadow S = aux_disk(), B = aux_box();
    const Mask in = S.contains(Tensor({{1.0, 2.0}, {2.0, 2.0}, {2.1, 2.0}}));
    check(in.tensor().data() == std::vector<double>{1.0, 1.0, 0.0}, "points of the disk");
    check(B.contains(vec({1.0, 4.0})).all() && !B.contains(vec({1.0, 4.001})).all(), "the box");
    check(B.contains(vec({1.0, 4.001}), "exact", 0.01).all(), "within a tolerance");
    // sets, by their vertices or those of their box
    const Zonotope small(vec({1.0, 2.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    const Zonotope large(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(S.contains(small) && !S.contains(large) && contains(S, small), "zonotopes");
    check(S.contains(small, "approx") && S.contains(SpectraShadow(small), "approx"), "approx");
    check(S.contains(SpectraShadow::empty(2)) && !SpectraShadow::empty(2).contains(S),
          "the empty set");
    check(!S.contains(Interval(vec({0.0, 2.0}), vec({INFINITY, 2.0}))), "an unbounded set");
    check(SpectraShadow::inf(2).contains(SpectraShadow::inf(2), "approx"), "the whole space");
    check(test::raises([&] { S.contains(vec({1.0})); }, Error::dimension_mismatch) &&
              test::raises([&] { S.contains(small, "sampling"); }, Error::not_supported) &&
              test::raises([&] { S.contains(small, "best"); }, Error::wrong_value) &&
              test::raises([&] { S.contains(S, "exact"); }, Error::not_supported),
          "refused");
    ChecksScope off(false);
    check(aux_box().contains(vec({0.5, 3.0})).all(), "with checks off");
    return test::finish("spectra_shadow contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
