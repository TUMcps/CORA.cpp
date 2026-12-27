// test_plot_halfspaces - a region for every halfspace

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polytope/plotHalfspaces.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const Polytope P(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, -1.0}}), Tensor({1.0, 1.0, 1.0}));
    Figure fig;
    plot_halfspaces(fig, P);
    check(fig.layers().size() == 3, "one layer a row");
    check(fig.layers()[0].rows.size() == 1 && fig.layers()[0].rows[0].a[0] == 1.0 &&
              fig.layers()[0].rows[0].b == 1.0,
          "the row");
    Figure three;
    plot_halfspaces(three, Polytope(Tensor({{0.0, 0.0, 1.0}}), Tensor({1.0})));
    check(three.layers().empty(), "a row outside the dimensions is the whole plane");
    check(test::raises([&] { plot_halfspaces(fig, P, {0, 2}); }, Error::wrong_value),
          "a dimension that is not there");
    ChecksScope off(false);
    plot_halfspaces(fig, P);
    check(fig.layers().size() == 6, "with the checks off");
    return test::finish("plot halfspaces");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
