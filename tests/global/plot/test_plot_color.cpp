// test_plot_color - cora_color: the shades of a reach set, the cycling palette, refused indices
//
// The shade of "CORA:reachSet" moves linearly from light to full blue as the index runs from 1 to
// the number of colors, "CORA:next" cycles through the seven colors of the palette, and an index
// below 1 or beyond the number of colors is refused, as CORA's positive integers.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: global/functions/verbose/plot/color/CORAcolor.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/color.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <string>

using namespace cora;
using namespace cora::plotting;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shades run from light to full blue in equal steps, and stay inside [0, 1].
void shades() {
    const Color light = cora_color("CORA:reachSet", 3, 1),
                middle = cora_color("CORA:reachSet", 3, 2),
                full = cora_color("CORA:reachSet", 3, 3);
    check(light.hex() == "#b0d2ff" && full.hex() == "#4596ff", "reachSet: the end shades");
    check(std::abs(middle.r - (light.r + full.r) / 2) < 1e-12, "reachSet: the middle shade");
    check(cora_color("CORA:reachSet").hex() == "#4596ff", "reachSet: one color is the full blue");
}

/// unsafeLight is CORA's light red, and safeLight is safe lightened in the same way (HSV).
void light_colors() {
    check(cora_color("CORA:unsafeLight").hex() == "#e7bcbc", "unsafeLight: CORA's value");
    const Color safe = cora_color("CORA:safe"), light = cora_color("CORA:safeLight");
    check(light.hex() == "#9cbd9f", "safeLight: a light green");
    // the value (largest channel) of both lightenings is 0.9585 times that of the color
    const double kv = cora_color("CORA:unsafeLight").r / cora_color("CORA:unsafe").r;
    check(std::abs(light.g - safe.g * kv) < 1e-4, "safeLight: the value of safe times the ratio");
    // the saturation (1 - smallest / largest) of both is 0.4485 times that of the color
    const double ks = (1 - cora_color("CORA:unsafeLight").g / cora_color("CORA:unsafeLight").r) /
                      (1 - cora_color("CORA:unsafe").g / cora_color("CORA:unsafe").r);
    const double saturation = 1 - std::min(light.r, light.b) / light.g;
    check(std::abs(saturation - ks * (1 - std::min(safe.r, safe.b) / safe.g)) < 1e-2,
          "safeLight: the saturation of safe times the ratio");
}

/// "CORA:next" takes the palette color of its index and cycles after seven.
void palette() {
    check(cora_color("CORA:next", 1, 1).hex() == cora_color("CORA:blue").hex(), "next: the first");
    check(cora_color("CORA:next", 1, 8).hex() == cora_color("CORA:blue").hex(), "next: it cycles");
    check(cora_color("CORA:next", 1, 7).hex() == cora_color("CORA:dark-red").hex(),
          "next: the last");
}

/// An index below 1 read before the palette, and a shade below 0 extrapolated: both are refused.
void refused_indices() {
    check(test::raises([] { cora_color("CORA:next", 1, 0); }, Error::wrong_value),
          "next: an index of 0");
    check(test::raises([] { cora_color("CORA:next", 1, -3); }, Error::wrong_value),
          "next: a negative index");
    check(test::raises([] { cora_color("CORA:reachSet", 3, 0); }, Error::wrong_value),
          "reachSet: an index of 0 is no shade");
    check(test::raises([] { cora_color("CORA:reachSet", 3, -1); }, Error::wrong_value),
          "reachSet: a negative index");
    check(test::raises([] { cora_color("CORA:reachSet", 0, 1); }, Error::wrong_value),
          "reachSet: no color");
    check(test::raises([] { cora_color("CORA:reachSet", 2, 3); }, Error::wrong_value),
          "reachSet: an index beyond the number of colors");
    check(!test::raises([] { cora_color("CORA:blue", 1, 0); }, Error::wrong_value),
          "a color that takes no index ignores it");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    shades();
    light_colors();
    palette();
    refused_indices();
    return test::finish("plot color");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
