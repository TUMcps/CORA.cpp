// test_plot_density - the density of reachable laws as shades
//
//   HAND       at most 20 layers, from light to dark; the darkest at the largest density, with the
//              label; the cells cover the m-sigma box
//   ERROR      three dimensions, m = 0, no sets

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/plot/density.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::plotting;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // one law N(0, I) with m = 2: the box [-2, 2]^2
    ReachSet<ProbZonotope> R;
    R.time_point = {ProbZonotope(Zonotope(vec({0.0, 0.0}), Tensor::zeros({0, 2})),
                                 Tensor({{1.0, 0.0}, {0.0, 1.0}}))};
    R.time_interval = R.time_point;
    Figure fig;
    plot_density(fig, R, {0, 1}, {.label = "laws", .color = "CORA:blue"}, 2);
    const auto &layers = fig.layers();
    check(!layers.empty() && layers.size() <= 20 && layers.back().label == "laws", "the layers");
    // the darkest layer is around the center, all of them fill the box
    double low = 0, high = 0, dark = 0;
    for (const Figure::Layer &layer : layers) {
        for (const auto &cell : layer.polygons) {
            for (const auto &p : cell) {
                low = std::min(low, p[0]);
                high = std::max(high, p[0]);
            }
        }
    }
    for (const auto &cell : layers.back().polygons) {
        for (const auto &p : cell) {
            dark = std::max({dark, std::abs(p[0]), std::abs(p[1])});
        }
    }
    check(close(low, -2.0) && close(high, 2.0) && dark < 0.4, "the box, and the darkest cells");
    check(layers.front().face.b > layers.back().face.b, "from light to dark");
    // errors
    check(
        test::raises([&] { plot_density(fig, R, {0, 1, 0}); }, Error::wrong_value) &&
            test::raises([&] { plot_density(fig, R, {0, 1}, {}, 0); }, Error::wrong_value) &&
            test::raises([&] { plot_density(fig, ReachSet<ProbZonotope>{}); }, Error::wrong_value),
        "refused: three dimensions, m = 0, no sets");
    ChecksScope off(false);
    Figure other;
    plot_density(other, R, {1, 0}, {.set = "tp"});
    check(!other.layers().empty(), "valid with checks off");
    return test::finish("plot density");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
