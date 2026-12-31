// test_plot_band - the band of filled polygons, against its definition
//
// A point lies in the face exactly if it is in the set and at most the band from the border, in
// fractions of the axes: random star polygons, combs with narrow teeth, holes, several pieces,
// unions of squares, and level sets cut off at the box.
//
// Syntax:
//           ./test_plot_band
//
// Inputs:
//           -
//
// Outputs:
//           exit status 0 if all checks pass
//
// See also: cora/global/plot/figure.h

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA fills its sets whole.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::plotting;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// How often the loops wind around p.
int winding(const Point &p, const std::vector<Outline> &loops) {
    int w = 0;
    for (const Outline &l : loops) {
        for (std::size_t i = 0; i < l.size(); ++i) {
            const Point &a = l[i], &b = l[(i + 1) % l.size()];
            const double left = cross(sub(b, a), sub(p, a));
            w += a[1] <= p[1] && b[1] > p[1] && left > 0 ? 1 : 0;
            w -= b[1] <= p[1] && a[1] > p[1] && left < 0 ? 1 : 0;
        }
    }
    return w;
}

// The distance of p to the loops.
double distance(const Point &p, const std::vector<Outline> &loops) {
    double d = 1e300;
    for (const Outline &l : loops) {
        for (std::size_t i = 0; i < l.size(); ++i) {
            d = std::min(d, segment_distance(p, l[i], l[(i + 1) % l.size()]));
        }
    }
    return d;
}

// A polygon with random radii around c, each corner in its own sector.
Outline star(Rng &rng, Point c, double radius, int n, double least) {
    const double pi = std::acos(-1.0);
    Outline out;
    for (int i = 0; i < n; ++i) {
        const std::vector<double> u = rng.uniform(2, 0.0, 1.0);
        const double a = 2 * pi * (i + 0.8 * u[0]) / n, r = radius * (least + (1 - least) * u[1]);
        out.push_back({c[0] + r * std::cos(a), c[1] + r * std::sin(a)});
    }
    return out;
}

// A bar with teeth and narrow gaps between them.
Outline comb(Rng &rng) {
    Outline out = {{-1.5, -1.0}};
    double x = -1.5;
    for (int k = 0; k < 5; ++k) {
        const std::vector<double> u = rng.uniform(2, 0.0, 1.0);
        const double h = 0.2 + 1.3 * u[0], w = 0.05 + 0.3 * u[1];
        out.insert(out.end(),
                   {{x + 0.2, -0.95}, {x + 0.2, h}, {x + 0.2 + w, h}, {x + 0.2 + w, -0.95}});
        x += 0.2 + w;
    }
    out.push_back({x + 0.2, -1.0});
    std::reverse(out.begin(), out.end()); // counter-clockwise
    return out;
}

// The face of the band of the polygons in the axes -2..2 x -3..3.
std::vector<Outline> band_face(std::vector<Outline> polygons, double band, bool unify) {
    Figure fig;
    Figure::Layer &l =
        fig.add_polygons(polygons, Color(), Color(), 1.0, "", false); // the loops as given
    l.polygons = std::move(polygons);
    l.unify = unify;
    l.band_width = band;
    return Figure::region_shape(l, -2, 2, -3, 3).faces;
}

// The number of random points where the face differs from the definition, off the borders.
int mismatches(Rng &rng, const std::vector<std::vector<Outline>> &sets,
               const std::vector<Outline> &face, double band) {
    const auto scaled = [](const Point &p) { return Point{p[0] / 4, p[1] / 6}; };
    std::vector<std::vector<Outline>> units = sets;
    for (auto &set : units) {
        for (Outline &l : set) {
            std::transform(l.begin(), l.end(), l.begin(), scaled);
        }
    }
    int wrong = 0;
    for (int k = 0; k < 1500; ++k) {
        const std::vector<double> u = rng.uniform(2, -1.0, 1.0);
        const Point p = {2 * u[0], 2 * u[1]}, q = scaled(p);
        bool want = false, near = false;
        for (const auto &set : units) {
            const double d = distance(q, set);
            want = want || (winding(q, set) != 0 && d <= band);
            near = near || std::abs(d - band) < 0.006 * band + 3e-4 || d < 3e-4;
        }
        wrong += !near && (winding(p, face) != 0) != want ? 1 : 0;
    }
    return wrong;
}

// Stars, combs, holes and several pieces.
void the_band_follows_its_definition() {
    Rng rng(29);
    int wrong = 0;
    for (int trial = 0; trial < 24; ++trial) {
        const double band = std::array{0.01, 0.03, 0.08, 0.2}[static_cast<std::size_t>(trial % 4)];
        const Outline a = star(rng, {0, 0}, 1.6, 4 + trial, 0.25), teeth = comb(rng);
        wrong += mismatches(rng, {{a}}, band_face({a}, band, false), band);
        wrong += mismatches(rng, {{teeth}}, band_face({teeth}, band, false), band);
        // a hole runs clockwise; two loops of one layer are one set with unify, else two
        const Outline outer = star(rng, {0, 0}, 1.8, 30, 0.75);
        Outline hole = star(rng, {0.1, 0}, 0.7, 12, 0.4);
        std::reverse(hole.begin(), hole.end());
        wrong += mismatches(rng, {{outer, hole}}, band_face({outer, hole}, band, true), band);
        const Outline left = star(rng, {-0.6, 0}, 1, 12, 0.3),
                      right = star(rng, {0.6, 0.2}, 1, 12, 0.3);
        wrong += mismatches(rng, {{left}, {right}}, band_face({left, right}, band, false), band);
        const Outline far = star(rng, {-1.2, 0}, 0.6, 9, 0.3),
                      off = star(rng, {1.2, 0}, 0.6, 9, 0.3);
        wrong += mismatches(rng, {{far, off}}, band_face({far, off}, band, true), band);
    }
    check(wrong == 0, "the face is the band: " + std::to_string(wrong) + " points differ");
}

// Unions of random squares, with necks, holes and pieces.
void the_union_of_sets_has_one_band() {
    Rng rng(31);
    int wrong = 0;
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<Outline> squares;
        for (int k = 0; k < 2 + trial % 9; ++k) {
            const std::vector<double> u = rng.uniform(3, -1.0, 1.0);
            const double x = 1.2 * u[0], y = 1.2 * u[1], s = 0.35 + 0.2 * u[2];
            squares.push_back({{x - s, y - s}, {x + s, y - s}, {x + s, y + s}, {x - s, y + s}});
        }
        const std::vector<Outline> set = union_polygons(squares);
        const double band = std::array{0.02, 0.05, 0.12}[static_cast<std::size_t>(trial % 3)];
        wrong += mismatches(rng, {set}, band_face(set, band, true), band);
    }
    check(wrong == 0, "the band of a union: " + std::to_string(wrong) + " points differ");
}

// Outlines that cross themselves or each other are the points that they wind around.
void crossing_outlines_are_united_first() {
    Rng rng(37);
    // a figure eight is its two triangles
    const Outline eight = {{-1.2, -1}, {1.2, 1}, {1.2, -1}, {-1.2, 1}},
                  left = {{0, 0}, {-1.2, 1}, {-1.2, -1}}, right = {{0, 0}, {1.2, -1}, {1.2, 1}};
    // a pentagram is the star of its ten corners
    const double pi = std::acos(-1.0), inner = 1.7 * std::cos(0.4 * pi) / std::cos(0.2 * pi);
    Outline pentagram, star10;
    for (int i = 0; i < 10; ++i) {
        const double r = i % 2 == 0 ? 1.7 : inner, a = pi / 2 + i * pi / 5;
        star10.push_back({r * std::cos(a), r * std::sin(a)});
    }
    for (int i = 0; i < 5; ++i) {
        pentagram.push_back(star10[static_cast<std::size_t>((4 * i) % 10)]);
    }
    // two squares that overlap, given as the loops of one layer
    const Outline low = {{-1.4, -1.4}, {0.4, -1.4}, {0.4, 0.4}, {-1.4, 0.4}},
                  high = {{-0.4, -0.4}, {1.4, -0.4}, {1.4, 1.4}, {-0.4, 1.4}};
    int wrong = 0;
    for (const double band : {0.02, 0.06, 0.15}) {
        wrong += mismatches(rng, {{left, right}}, band_face({eight}, band, false), band);
        wrong += mismatches(rng, {{star10}}, band_face({pentagram}, band, false), band);
        wrong += mismatches(rng, {union_polygons({low, high})}, band_face({low, high}, band, true),
                            band);
    }
    check(wrong == 0, "crossing outlines: " + std::to_string(wrong) + " points differ");
}

// Convex loops of one set go the general way, a single one is cut row by row: the same face.
void convex_sets_agree() {
    const Outline left = {{-1.5, -1}, {-0.5, -1}, {-0.5, 1}, {-1.5, 1}},
                  right = {{0.2, -1}, {1.7, -0.6}, {1.4, 1}, {0.5, 0.8}};
    double both = 0, apart = 0;
    for (const Outline &p : band_face({left, right}, 0.04, true)) {
        both += area(p);
    }
    for (const Outline &p : {left, right}) {
        for (const Outline &q : band_face({p}, 0.04, true)) {
            apart += area(q);
        }
    }
    check(apart > 0 && std::abs(both - apart) < 1e-3, "convex: both ways give one face");
}

// A level set is cut off at the box of the figure; the cut is no border and has no band.
void a_cut_off_level_set_has_no_band_along_the_cut() {
    Figure fig;
    fig.xlim = std::array<double, 2>{-2, 2};
    fig.ylim = std::array<double, 2>{-2, 2};
    // 1 <= x^2 + y^2 <= 9, the outer circle beyond the corners of the box
    const tensor::Expr x = tensor::Expr::var(0), y = tensor::Expr::var(1);
    const tensor::Expr r = x * x + y * y;
    const sets::LevelSet ring((r - 1.0) * (r - 9.0), 2, sets::CompOp::le);
    plot(fig, ring, {0, 1}, {.band_width = 0.05});
    const std::vector<Outline> face = Figure::region_shape(fig.layers().at(0), -2, 2, -2, 2).faces;
    check(winding({1.05, 0}, face) != 0, "the band along the border of the set");
    check(winding({1.6, 0}, face) == 0, "nothing inside");
    check(winding({1.95, 0}, face) == 0 && winding({-1.9, -1.9}, face) == 0, "no band on the box");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_band_follows_its_definition();
    the_union_of_sets_has_one_band();
    crossing_outlines_are_united_first();
    convex_sets_agree();
    a_cut_off_level_set_has_no_band_along_the_cut();
    return test::finish("plot band");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
