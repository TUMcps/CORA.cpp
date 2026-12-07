// split - the halves of a constrained polynomial zonotope along a coordinate, as CORA's split
//
// The box I (default: interval()) is cut at the middle of side dim, (inf + sup) / 2 as CORALean's
// splitAt; each half is a zonotope of one generator per side (CORALean's Interval.zonotope),
// made a constrained polynomial zonotope and intersected with the set (CORALean's splitWith).
//
// Syntax:
//           [S1, S2] = cPZ.split(dim);
//           [S1, S2] = cPZ.split(dim, I);
//
// Inputs:
//           dim - the coordinate (0-based)
//           I - a box that holds the set
//
// Outputs:
//           S1, S2 - the lower and the upper half
//
// See also: con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::split are wrong.
void aux_check_inputs(const ConPolyZono &self, int64_t d) {
    if (!(d >= 0 && d < self.dim())) {
        CORA_FAIL(Error::wrong_value, "split: the coordinate " + std::to_string(d) +
                                          " is not one of the " + std::to_string(self.dim()) +
                                          " dimensions");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<ConPolyZono, ConPolyZono> ConPolyZono::split(int64_t d,
                                                       const std::optional<Interval> &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, d);
    }

    // 1. the box to cut
    const Interval box = I ? *I : interval();
    // 2. the ends of the box
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    // 3. its middle along the split coordinate
    const double mid = (lo[std::size_t(d)] + hi[std::size_t(d)]) * 0.5;
    // 4. the ends of the two halves
    std::vector<double> lo2 = lo, hi1 = hi;
    // 5. the lower half ends at the middle
    hi1[std::size_t(d)] = mid;
    // 6. the upper half starts at the middle
    lo2[std::size_t(d)] = mid;
    // 7. the lower half
    const Interval I1(box.inf(), Tensor::like(box.sup(), hi1, {dim()}));
    // 8. the upper half
    const Interval I2(Tensor::like(box.inf(), lo2, {dim()}), box.sup());
    // 9. the set cut by each half
    return {intersect(ConPolyZono(I1)), intersect(ConPolyZono(I2))};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
