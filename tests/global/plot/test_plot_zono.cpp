// test_plot_zono - a constrained zonotope and its zonotope

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/plotZono.m
// CORA: contSet/@conZonotope/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square of two factors cut by x1 + x2 = 1.
ConZonotope cut() {
    return {vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{1.0, 1.0}}), vec({1.0})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Figure fig;
    plot_zono(fig, cut());
    check(fig.layers().size() == 2 && !fig.layers()[0].filled && fig.layers()[1].filled,
          "the zonotope unfilled, the set on it");
    Figure one;
    plot(one, cut());
    check(one.layers().size() == 1 && !one.layers()[0].polygons.empty(), "the plot of the set");
    check(test::raises([&] { plot_zono(fig, cut(), {0, 5}); }, Error::wrong_value),
          "a dimension that is not there");
    ChecksScope off(false);
    plot_zono(fig, cut());
    check(fig.layers().size() == 4, "with the checks off");
    return test::finish("plot zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
