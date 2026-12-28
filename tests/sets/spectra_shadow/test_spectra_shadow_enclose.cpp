// test_spectra_shadow_enclose - the hull with another set or with an image of the set
//
//   HAND       [0, 1] and 2 [0, 1] + [3, 4]: a point between
//   ERROR      a matrix of another size

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

#include <vector>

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
    const SpectraShadow S = aux_line(0, 1);
    const SpectraShadow E = S.enclose(Tensor({{2.0}}), aux_line(3, 4));
    // the image is [3, 6]; half of 1 and half of 2 x 1 + 4
    const SpectraShadow image = S.linear_map(Tensor({{2.0}})).plus(aux_line(3, 4));
    const std::vector<double> half = test::hull_variables(S, {1.0}, image, {1.0, 1.0, 1.0}, 0.5);
    check(close(E.A(), S.convex_hull(image).A()) && test::holds(E, half) &&
              close(test::point(E, half), {3.5}),
          "a point between the set and its image");
    check(
        close(S.enclose(aux_line(2, 3)).A(), S.convex_hull(aux_line(2, 3)).A()) &&
            static_cast<const ContSet &>(S).enclose(Interval(vec({2.0}), vec({3.0}))).class_id() ==
                ClassId::spectra_shadow,
        "with another set");
    check(test::raises([&] { S.enclose(Tensor({{1.0, 0.0}}), S); }, Error::dimension_mismatch),
          "refused: a matrix (1, 2)");
    ChecksScope off(false);
    check(S.enclose(S).dim() == 1, "valid with checks off");
    return test::finish("spectra_shadow enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
