// test_spectra_shadow_linear_map - the image under a matrix, the projection and the translation
//
//   HAND       a point of a disk, mapped, projected and moved
//   ERROR      a matrix with other columns

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/mtimes.m
// CORA: contSet/@spectraShadow/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow disk(Ellipsoid(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
    const SpectraShadow S = disk.linear_map(Tensor({{1.0, 1.0}, {0.0, 2.0}, {1.0, 0.0}}));
    check(S.dim() == 3 && test::holds(S, {1.6, 0.8, 1.6, 0.8}) &&
              !test::holds(S, {2.1, 0.0, 2.1, 0.0}) && !test::holds(S, {1.6, 0.8, 1.6, 0.0}) &&
              close(test::point(S, {1.6, 0.8, 1.6, 0.8}), {2.4, 1.6, 1.6}),
          "the image");
    const Set y = disk.project({1}), moved = disk.minus(vec({1.0, 1.0}));
    check(close(test::point(y.as<SpectraShadow>(), {1.6, 0.8}), {0.8}) &&
              close(test::point(moved.as<SpectraShadow>(), {1.6, 0.8}), {0.6, -0.2}),
          "projected and moved");
    check(test::raises([&] { disk.linear_map(Tensor({{1.0}})); }, Error::dimension_mismatch),
          "refused: one column");
    ChecksScope off(false);
    check(disk.linear_map(Tensor({{1.0, 0.0}})).dim() == 1, "valid with checks off");
    return test::finish("spectra_shadow linear_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
