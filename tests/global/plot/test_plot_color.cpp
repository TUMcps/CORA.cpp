// test_plot_color - cora_color: shades, palette, refused indices, output colors, ":text"
//
// The shade of "CORA:reachSet" moves linearly from light to full blue as the index runs from 1 to
// the number of colors, "CORA:next" cycles through the seven colors of the palette, and an index
// below 1 or beyond the number of colors is refused, as CORA's positive integers. The named
// colors of messages and figures have their values, and ":text" darkens a color to read on white.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       08-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: global/functions/verbose/plot/color/CORAcolor.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/color.h"
#include "testing.h"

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

/// unsafeLight is the triple of cora-macs; both light colors are their color mixed 20% with white.
void light_colors() {
    const Color unsafe = cora_color("CORA:unsafe"), safe = cora_color("CORA:safe");
    const Color unsafe_light = cora_color("CORA:unsafeLight"),
                safe_light = cora_color("CORA:safeLight");
    check(unsafe_light.r == 0.9882 && unsafe_light.g == 0.9098 && unsafe_light.b == 0.9137,
          "unsafeLight: the triple of cora-macs");
    // pgf's safe!20: 0.2 of the color and 0.8 of white, per channel
    check(std::abs(safe_light.r - (0.2 * safe.r + 0.8)) < 5e-5 &&
              std::abs(safe_light.g - (0.2 * safe.g + 0.8)) < 5e-5 &&
              std::abs(safe_light.b - (0.2 * safe.b + 0.8)) < 5e-5,
          "safeLight: safe mixed 20% with white");
    check(safe_light.r == 0.8941 && safe_light.g == 0.9545 && safe_light.b == 0.8996,
          "safeLight: its triple");
    // cora-macs's unsafeLight is that rule for unsafe, up to its rounding
    check(std::abs(unsafe_light.g - (0.2 * unsafe.g + 0.8)) < 1e-3, "unsafeLight: the same rule");
    // unknownLight by the rule of safeLight
    const Color unknown = cora_color("CORA:unknown"),
                unknown_light = cora_color("CORA:unknownLight");
    check(std::abs(unknown_light.r - (0.2 * unknown.r + 0.8)) < 5e-5 &&
              std::abs(unknown_light.g - (0.2 * unknown.g + 0.8)) < 5e-5 &&
              std::abs(unknown_light.b - (0.2 * unknown.b + 0.8)) < 5e-5,
          "unknownLight: unknown mixed 20% with white");
}

/// The colors of messages and figures, and ":text", the color darkened to read on white.
void output_colors() {
    check(cora_color("CORA:error").hex() == "#ff3300", "error: the red of the logo");
    check(cora_color("CORA:muted").hex() == "#6b7280", "muted: the grey of the borders");
    check(cora_color("CORA:legendFill").hex() == "#ffffff" &&
              cora_color("CORA:legendEdge").hex() == "#cccccc" &&
              cora_color("CORA:frame").hex() == "#bbbbbb",
          "the legend and the frame of a figure");
    check(cora_color("CORA:safe:text").hex() == "#2f7c3a" &&
              cora_color("CORA:unsafe:text").hex() == "#a2464d" &&
              cora_color("CORA:unknown:text").hex() == "#957609",
          "text: the verdicts darker");
    check(test::raises([] { cora_color("CORA:safe:bright"); }, Error::wrong_value),
          "an unknown variant");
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
    output_colors();
    refused_indices();
    return test::finish("plot color");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
