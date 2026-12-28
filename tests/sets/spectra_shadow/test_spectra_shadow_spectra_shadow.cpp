// test_spectra_shadow_spectra_shadow - the constructors of a spectrahedral shadow
//
//           S = {{ c + G' beta | A_0 + beta_1 A_1 + ... + beta_m A_m is positive semidefinite }}
//
//   HAND       the unit disk by its matrices, its image as an ellipse, and as an existential form
//   ERROR      matrices that are not symmetric or not square, a center or generators of another
//   size

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/spectraShadow.m
// CORA: contSet/@spectraShadow/copy.m
// CORA: contSet/@spectraShadow/dim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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
    // [1 + x, y; y, 1 - x] >= 0 is the unit disk
    const Tensor A = Tensor::concat({Tensor({{1.0, 0.0}, {0.0, 1.0}}).expand_dims(0),
                                     Tensor({{1.0, 0.0}, {0.0, -1.0}}).expand_dims(0),
                                     Tensor({{0.0, 1.0}, {1.0, 0.0}}).expand_dims(0)},
                                    0);
    const SpectraShadow disk(A);
    check(disk.dim() == 2 && disk.num_generators() == 2 && close(disk.c(), {0.0, 0.0}) &&
              close(disk.generators(), {1.0, 0.0, 0.0, 1.0}),
          "a spectrahedron");
    check(test::holds(disk, {0.6, 0.8}) && !test::holds(disk, {0.7, 0.8}), "the unit disk");
    const SpectraShadow ellipse(A, vec({1.0, 1.0, 1.0}),
                                Tensor({{2.0, 0.0, 1.0}, {0.0, 3.0, 0.0}}));
    check(ellipse.dim() == 3 && close(test::point(ellipse, {0.6, 0.8}), {2.2, 3.4, 1.6}),
          "an image in three dimensions");
    // the points x for which some y gives a point of the disk: [-1, 1]
    const SpectraShadow line = SpectraShadow::from_existential(A.slice(0, 0, 2), A.slice(0, 2, 3));
    check(line.dim() == 1 && line.num_generators() == 2 && test::holds(line, {0.6, 0.8}) &&
              close(test::point(line, {0.6, 0.8}), {0.6}),
          "the existential form");
    // errors
    const auto refuses = [](const auto &make) {
        return test::raises(make, Error::wrong_input_in_constructor);
    };
    check(refuses([] { SpectraShadow(Tensor({{1.0}})); }) &&
              refuses([] { SpectraShadow(Tensor({{1.0, 2.0}, {0.0, 1.0}}).expand_dims(0)); }) &&
              refuses([&] { SpectraShadow(A, vec({0.0})); }) &&
              refuses([&] { SpectraShadow(A, vec({0.0}), Tensor({{1.0}})); }) &&
              refuses([&] { SpectraShadow::from_existential(A, Tensor::zeros({1, 3, 3})); }),
          "refused: no stack, not symmetric, c and G of other sizes, B and C that differ");
    ChecksScope off(false);
    check(SpectraShadow(A).dim() == 2, "valid with checks off");
    return test::finish("spectra_shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
