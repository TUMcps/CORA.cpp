// test_spectra_shadow_polytope - polytopes inside and around a spectrahedral shadow
//
//   HAND       a disk and a box, inner and outer, dimensions 1 and 3
//   EDGE       the empty set, the whole space
//   ERROR      the type, the splits, the dimension

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/polytope.m
// CORA: contSet/@spectraShadow/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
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
    const SpectraShadow S = aux_disk();
    const Tensor d = vec({1.0, 1.0});
    const double edge = 3.0 + std::sqrt(2.0);
    const double inner = S.polytope().support_function(d).item();
    const double outer = S.polytope("outer").support_function(d).item();
    check(inner <= edge + 1e-6 && inner > edge - 0.01 && outer >= edge - 1e-9 &&
              outer < edge + 0.01,
          "the disk between its polytopes");
    check(close(aux_box().polytope("outer", 5).support_function(d).item(), 5.0), "the box");
    const SpectraShadow line(Interval(vec({1.0}), vec({2.0})));
    check(close(line.polytope().support_function(vec({1.0})).item(), 2.0), "a line");
    const SpectraShadow ball(Interval(vec({0.0, 0.0, 0.0}), vec({1.0, 1.0, 1.0})));
    check(ball.polytope("outer", 50).support_function(vec({1.0, 0.0, 0.0})).item() >= 1.0 - 1e-9,
          "space");
    // the empty set, the whole space and the refusals
    check(SpectraShadow::empty(2).polytope().representsa("emptySet"), "the empty set");
    check(SpectraShadow::inf(2).polytope("outer").representsa("fullspace"), "the whole space");
    check(test::raises([&] { S.polytope("both"); }, Error::wrong_value) &&
              test::raises([&] { S.polytope("inner", -1); }, Error::wrong_value) &&
              test::raises([&] { SpectraShadow::inf(4).polytope(); }, Error::not_supported),
          "refused");
    ChecksScope off(false);
    check(aux_box().polytope("outer").is_bounded(), "with checks off");
    return test::finish("spectra_shadow polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
