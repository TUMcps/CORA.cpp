// test_spectra_shadow_rand_point - random points of a spectrahedral shadow
//
//   HAND       each type in a disk, a box and a segment; a point
//   EDGE       the empty set, no points
//   ERROR      an unknown type, an unbounded set

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include "cora/global/rng.h"
#include <cmath>
#include <string>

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
    const SpectraShadow segment = B.linear_map(Tensor({{1.0, 0.0}, {1.0, 0.0}}));
    for (const std::string type : {"standard", "uniform", "uniform:hitAndRun", "extreme",
                                   "uniform:ballWalk", "uniform:billiardWalk"}) {
        Rng rng(3);
        for (const SpectraShadow &set : {S, B, segment}) {
            const Tensor p = set.rand_point(5, type, rng);
            check(p.size(0) == 5 && set.contains(p, "exact", 1e-6).all(), "points of " + type);
        }
    }
    const SpectraShadow point = S.linear_map(Tensor({{0.0, 0.0}, {0.0, 0.0}}));
    check(close(point.rand_point(2), Tensor({{0.0, 0.0}, {0.0, 0.0}}), 1e-6), "a point");
    check(SpectraShadow::empty(2).rand_point(3).size(0) == 0 && S.rand_point(0).size(0) == 0,
          "no points");
    check(test::raises([&] { S.rand_point(1, "gaussian"); }, Error::not_supported) &&
              test::raises([&] { SpectraShadow::inf(2).rand_point(1); }, Error::not_supported),
          "refused");
    ChecksScope off(false);
    check(S.rand_point(2).size(0) == 2, "with checks off");
    return test::finish("spectra_shadow rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
