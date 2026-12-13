// color - an RGB color of the plots, and the named colors of the CORA scheme
//
// A color is three components in [0, 1]. A name converts to a color implicitly, so that options
// read `{.color = "CORA:red"}`. The names are "CORA:<name>" with <name> one of reachSet, next,
// initialSet, finalSet, simulations, unsafe, unsafeLight, safe, safeLight, unknown, unknownLight,
// invariant, highlight1, highlight2, error, muted, legendFill, legendEdge, frame, the palette
// names blue, red, yellow, purple, green, light-blue, dark-red or their numbers color1 ... color7.
// A name may end in ":light" or ":dark" (mixed with white or black) or ":text" (darker, to read on
// white). Every color of the library is one of these names (color.cpp lists their values).
//
// Syntax:
//           Color c;
//           Color c(r, g, b);
//           Color c = "CORA:red";
//           Color c = cora_color(identifier);
//           Color c = cora_color(identifier, num_colors);
//           Color c = cora_color(identifier, num_colors, cidx);
//           Color c = cora_color(identifier, num_colors, cidx, alpha);
//           std::string h = c.hex();
//
// Inputs:
//           r - the red component in [0, 1]
//           g - the green component in [0, 1]
//           b - the blue component in [0, 1]
//           identifier - the name of a color, "CORA:<name>", or with ":light", ":dark" or
//             ":text"
//           num_colors - the number of shades of "CORA:reachSet" (default 1)
//           cidx - the shade of "CORA:reachSet" or the palette index of "CORA:next" (default 1)
//           alpha - the share of the color in the mix with white (":light") or black (":dark")
//             (default 0.2)
//
// Outputs:
//           c - the color; black without arguments
//           h - the color as "#rrggbb"
//
// See also: cora/global/plot/plot.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <string>

namespace cora::plotting {

/// An RGB color, each component in [0, 1]. A CORA identifier converts to it implicitly, so
/// options read `{.color = "CORA:red"}`.
struct Color {
    /// The red part, in [0, 1].
    double r = 0;
    /// The green part, in [0, 1].
    double g = 0;
    /// The blue part, in [0, 1].
    double b = 0;

    /// The color black.
    Color() = default;

    /// The color of the red, green and blue parts in [0, 1].
    Color(double red, double green, double blue) : r(red), g(green), b(blue) {}

    /// The color with the CORA identifier.
    Color(const char *identifier);

    /// The color with the CORA identifier.
    Color(const std::string &identifier);

    /// The color as "#rrggbb".
    std::string hex() const;
};

/// The color of `identifier`: a CORA name ("CORA:reachSet", "CORA:unknownLight", "CORA:muted",
/// ...), a palette name ("CORA:blue") or its number ("CORA:color3"); ":light" or ":dark" mixes it
/// by `alpha`, ":text" darkens it to read on white.
Color cora_color(const std::string &identifier, int num_colors = 1, int cidx = 1,
                 double alpha = 0.2);

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
