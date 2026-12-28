// test_spectra_shadow_intersect - the intersection
//
//   HAND       a disk and a half plane: a point is in both or not in the result, over a grid; two
//              intervals that do not meet have no solution, by a multiplier
//   ERROR      a set of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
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
    const SpectraShadow disk(Ellipsoid(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
    const Polytope right(Tensor({{-1.0, 0.0}}), vec({-0.5}));
    const SpectraShadow S = intersect(disk, right).as<SpectraShadow>();
    for (double x = -1; x <= 1; x += 0.25) {
        for (double y = -1; y <= 1; y += 0.25) {
            // the point as a member of both sets
            check(test::holds(S, {x, y, x, y, x, y}) == (x * x + y * y <= 1 && x >= 0.5),
                  "the common points");
            check(!test::holds(S, {x, y, x + 0.1, y, x, y}), "one point of both sets");
        }
    }
    // [0, 1] and [2, 3]: (1 - x1) + (x2 - 2) + (x1 - z) + (z - x2) = -1, so that no z solves it
    const SpectraShadow none = aux_line(0, 1).intersect(aux_line(2, 3));
    const double certificate = test::bound(none, {0.0}, {{1, 0.5}, {2, 0.5}, {5, 1.0}, {6, 1.0}});
    check(close(certificate, -1.0), "no common point");
    check(test::raises([&] { disk.intersect(aux_line(0, 1)); }, Error::dimension_mismatch),
          "refused: another dimension");
    ChecksScope off(false);
    check(aux_line(0, 2).intersect(aux_line(1, 3)).dim() == 1, "valid with checks off");
    return test::finish("spectra_shadow intersect");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
