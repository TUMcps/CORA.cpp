// test_spectra_shadow_vertices - the vertices around a spectrahedral shadow
//
//   HAND       a box and a disk; dimension 4
//   EDGE       the empty set

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no vertices of this class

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
    const Tensor V = aux_disk().vertices();
    check(V.size(1) == 2 && close(V.slice(1, 0, 1).max().item(), 2.0, 0.01) &&
              V.slice(1, 0, 1).max().item() >= 2.0 - 1e-9,
          "around the disk");
    const Tensor B = aux_box().vertices();
    check(test::vertex_support(B, {1.0, 1.0}) >= 5.0 - 1e-9 &&
              test::vertex_support(B, {1.0, 1.0}) <= 5.05 &&
              test::vertex_support(B, {-1.0, -1.0}) >= -2.0 - 1e-9,
          "around the box");
    check(aux_box().cart_prod(aux_box()).vertices().size(0) == 16, "dimension 4: the box");
    check(SpectraShadow::empty(2).vertices().size(0) == 0, "the empty set");
    ChecksScope off(false);
    check(aux_box().vertices().size(1) == 2, "with checks off");
    return test::finish("spectra_shadow vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
