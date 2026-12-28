// test_spectra_shadow_is_full_dim - whether a spectrahedral shadow has an interior
//
//   HAND       a disk, a box, their images on a line and on a point
//   EDGE       the empty set
//   ERROR      a negative tolerance

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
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
    const Tensor line = Tensor({{1.0, 0.0}, {1.0, 0.0}});
    check(aux_disk().is_full_dim() && aux_box().is_full_dim(), "full");
    const auto [full, X] = aux_disk().linear_map(line).is_full_dim_subspace();
    check(!full && X.size(1) == 1 && close(std::abs(X.data()[0]), std::abs(X.data()[1]), 1e-4) &&
              close(std::abs(X.data()[0]), std::sqrt(0.5), 1e-4),
          "a segment on the diagonal");
    check(!aux_box().linear_map(line).is_full_dim(), "of a box too");
    check(aux_box().linear_map(line.zeros_like()).is_full_dim_subspace().second.size(1) == 0,
          "a point");
    check(!SpectraShadow::empty(2).is_full_dim(), "the empty set");
    check(test::raises([&] { aux_box().is_full_dim(-1.0); }, Error::wrong_value), "refused");
    ChecksScope off(false);
    check(aux_box().is_full_dim(), "with checks off");
    return test::finish("spectra_shadow is_full_dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
