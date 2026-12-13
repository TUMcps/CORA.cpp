// color - the named colors of the plots: palette, special colors and their light and dark mixes
//
// A name is "CORA:<name>[:variant]". The <name> is a palette color (blue, red, yellow, purple,
// green, light-blue, dark-red, or color1 ... color7 by number), "next" (the palette color number
// cidx, cycling through the seven), "reachSet" (the blue of a reachable set), a color of sets:
// initialSet, finalSet, simulations, unsafe, unsafeLight, safe, safeLight, unknown, unknownLight,
// invariant, highlight1, highlight2 (the light ones are their color mixed 20% with white), or a
// color of the rest of the output: error (#FF3300, the red of the logo), muted (#6B7280, borders),
// legendFill, legendEdge (a legend's box) and frame (the wire frame of a 3-D plot). ":light" mixes
// the color with white, ":dark" with black, alpha being its share; ":text" darkens it to read on
// white. Raises Error::wrong_value if the identifier is no such name, the variant is unknown, cidx
// is below 1 for "reachSet" and "next", num_colors is below 1 for "reachSet", or cidx exceeds
// num_colors for "reachSet".
//
// Syntax:
//           c = cora_color(identifier);
//           c = cora_color(identifier, num_colors);
//           c = cora_color(identifier, num_colors, cidx);
//           c = cora_color(identifier, num_colors, cidx, alpha);
//           s = c.hex();
//
// Inputs:
//           identifier - "CORA:<name>", or with ":light", ":dark" or ":text"
//           num_colors - the number of shades of "CORA:reachSet", from light blue (cidx 1) to full
//             blue (cidx num_colors) in equal steps (default 1)
//           cidx - the shade of "CORA:reachSet", or the palette index of "CORA:next" (default 1)
//           alpha - the share of the color in the mix with white or black (default 0.2)
//
// Outputs:
//           c - the color (r, g, b) in [0, 1]
//           s - the color as "#rrggbb"
//
// See also: cora/global/plot/plot.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: global/functions/verbose/plot/color/CORAcolor.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/color.h"
#include "cora/global/error.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

std::vector<std::string> aux_split(const std::string &s) {
    std::vector<std::string> parts;
    std::stringstream in(s);
    for (std::string part; std::getline(in, part, ':');) {
        parts.push_back(part);
    }
    return parts;
}

// The default palette of MATLAB, which CORA uses as color1 .. color7.
const std::vector<std::pair<std::string, Color>> &aux_palette() {
    static const std::vector<std::pair<std::string, Color>> palette = {
        {"blue", {0.0, 0.4470, 0.7410}},       {"red", {0.8500, 0.3250, 0.0980}},
        {"yellow", {0.9290, 0.6940, 0.1250}},  {"purple", {0.4940, 0.1840, 0.5560}},
        {"green", {0.4660, 0.6740, 0.1880}},   {"light-blue", {0.3010, 0.7450, 0.9330}},
        {"dark-red", {0.6350, 0.0780, 0.1840}}};
    return palette;
}

// unknown is safe's lightness and chroma at hue 90; unsafeLight is cora-macs's triple.
Color aux_named(const std::string &name, const std::string &identifier, int num_colors, int cidx) {
    // the colors of sets and specifications
    static const std::map<std::string, Color> special = {
        {"initialSet", {1.0, 1.0, 1.0}},           {"finalSet", {0.9, 0.9, 0.9}},
        {"simulations", {0.0, 0.0, 0.0}},          {"unsafe", {0.9451, 0.5529, 0.5686}},
        {"unsafeLight", {0.9882, 0.9098, 0.9137}}, {"safe", {0.4706, 0.7725, 0.4980}},
        {"safeLight", {0.8941, 0.9545, 0.8996}},   {"invariant", {0.4706, 0.7725, 0.4980}},
        {"highlight1", {1.0, 0.6824, 0.2980}},     {"highlight2", {0.6235, 0.7294, 0.2118}},
        {"unknown", {0.8824, 0.7451, 0.3608}},     {"unknownLight", {0.9765, 0.949, 0.8722}}};
    // the colors of the rest of the output: messages, legends and frames
    static const std::map<std::string, Color> output = {{"error", {1.0, 0.2, 0.0}},
                                                        {"muted", {0.4196, 0.4471, 0.502}},
                                                        {"legendFill", {1.0, 1.0, 1.0}},
                                                        {"legendEdge", {0.8, 0.8, 0.8}},
                                                        {"frame", {0.7333, 0.7333, 0.7333}}};
    const Color main(0.2706, 0.5882, 1.0), worse(0.6902, 0.8235, 1.0);
    // a shade or a palette index is a positive integer, as CORA's
    if (name == "reachSet" || name == "next") {
        if (cidx < 1 || num_colors < 1) {
            CORA_FAIL(Error::wrong_value, "the color index and the number of colors "
                                          "must be at least 1, got " +
                                              std::to_string(cidx) + " and " +
                                              std::to_string(num_colors));
        }
    }
    if (name == "reachSet") {
        if (cidx > num_colors) {
            CORA_FAIL(Error::wrong_value, "the color index must not exceed the number "
                                          "of colors");
        }
        // the first and last color are the extremes
        if (cidx == num_colors) {
            return main;
        }
        if (cidx == 1) {
            return worse;
        }
        // In between, the shade moves linearly from the light to the full blue.
        const double t = (cidx - 1.0) / (num_colors - 1.0);
        return {worse.r + (main.r - worse.r) * t, worse.g + (main.g - worse.g) * t,
                worse.b + (main.b - worse.b) * t};
    }
    // The remaining names: "next", the special colors, and the palette by name or number.
    const auto &palette = aux_palette();
    if (name == "next") {
        return palette[static_cast<std::size_t>((cidx - 1) % 7)].second;
    }
    if (special.count(name)) {
        return special.at(name);
    }
    if (output.count(name)) {
        return output.at(name);
    }
    for (std::size_t i = 0; i < palette.size(); ++i) {
        if (name == palette[i].first || name == "color" + std::to_string(i + 1)) {
            return palette[i].second;
        }
    }
    CORA_FAIL(Error::wrong_value, "not a CORA color: '" + identifier +
                                      "' is not a CORA color; see the "
                                      "list in cora/global/plot/color.h");
}

// The parts of "CORA:<name>" or "CORA:<name>:<variant>".
std::vector<std::string> aux_color_parts(const std::string &identifier) {
    const std::vector<std::string> parts = aux_split(identifier);
    if (parts.size() < 2 || parts[0] != "CORA") {
        CORA_FAIL(Error::wrong_value,
                  "not a CORA color: '" + identifier +
                      "' is not a CORA color; use \"CORA:<name>\", e.g. \"CORA:blue\"");
    }
    return parts;
}

// A colour in OKLab.
struct Lab {
    double l, a, b;
};

// sRGB in [0, 1] to linear light, and back.
double aux_linear(double c) {
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

double aux_gamma(double c) {
    return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1 / 2.4) - 0.055;
}

// sRGB to OKLab (Ottosson 2020).
Lab aux_oklab(const Color &c) {
    const double r = aux_linear(c.r), g = aux_linear(c.g), b = aux_linear(c.b);
    const double l = std::cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const double m = std::cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const double s = std::cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return {0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s};
}

// OKLab to linear sRGB, which may lie outside [0, 1].
std::array<double, 3> aux_linear_rgb(const Lab &c) {
    const double l = std::pow(c.l + 0.3963377774 * c.a + 0.2158037573 * c.b, 3);
    const double m = std::pow(c.l - 0.1055613458 * c.a - 0.0638541728 * c.b, 3);
    const double s = std::pow(c.l - 0.0894841775 * c.a - 1.2914855480 * c.b, 3);
    return {4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s};
}

// The colour for text on white (":text"): OKLCH lightness 0.233 lower, chroma lowered into sRGB.
Color aux_text(const Color &c) {
    Lab lab = aux_oklab(c);
    lab.l -= 0.233;
    for (int step = 0; step < 100; ++step) {
        const std::array<double, 3> rgb = aux_linear_rgb(lab);
        const double edge = 1e-9; // NOLINT(tolerance): the rounding at the edge of sRGB
        if (std::all_of(rgb.begin(), rgb.end(),
                        [edge](double v) { return v >= -edge && v <= 1 + edge; })) {
            return {aux_gamma(std::clamp(rgb[0], 0.0, 1.0)),
                    aux_gamma(std::clamp(rgb[1], 0.0, 1.0)),
                    aux_gamma(std::clamp(rgb[2], 0.0, 1.0))};
        }
        lab.a *= 0.98;
        lab.b *= 0.98;
    }
    return {0.0, 0.0, 0.0};
}

// The color, its mix with white (light) or black (dark), or its darker shade for text (text).
Color aux_variant(Color c, const std::string &variant, double alpha) {
    auto mix = [&](double base) {
        c = Color(base * (1 - alpha) + c.r * alpha, base * (1 - alpha) + c.g * alpha,
                  base * (1 - alpha) + c.b * alpha);
    };
    if (variant == "light") {
        mix(1.0);
    } else if (variant == "dark") {
        mix(0.0);
    } else if (variant == "text") {
        c = aux_text(c);
    } else if (variant != "none") {
        CORA_FAIL(Error::wrong_value, "unknown color variant '" + variant +
                                          "'; use \":light\", \":dark\" or \":text\"");
    }
    return c;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Construction ------------------------------------------------------------------------------------

Color::Color(const char *identifier) : Color(cora_color(identifier)) {
    // the color is the CORA color of the identifier
}

Color::Color(const std::string &identifier) : Color(cora_color(identifier)) {
    // the color is the CORA color of the identifier
}


// Output ------------------------------------------------------------------------------------------

// Each component as two hex digits.
std::string Color::hex() const {
    // 1. the text
    char out[8];
    // 2. a component as a byte
    auto byte = [](double v) { return static_cast<int>(std::lround(v * 255)); };
    // 3. the three bytes in hex
    std::snprintf(out, sizeof out, "#%02x%02x%02x", byte(r), byte(g), byte(b));
    // 4. result
    return out;
}

// The identifier is "CORA:<name>[:variant]"; the variant mixes the named color with white or black.
Color cora_color(const std::string &identifier, int num_colors, int cidx, double alpha) {
    // 1. the parts of "CORA:<name>:<variant>"
    const std::vector<std::string> parts = aux_color_parts(identifier);
    // 2. the base color of the name
    const Color c = aux_named(parts[1], identifier, num_colors, cidx);
    // 3. the variant, if any
    const std::string variant = parts.size() > 2 ? parts[2] : "none";
    // 4. the base color, or its mix with white (light) or black (dark)
    return aux_variant(c, variant, alpha);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
