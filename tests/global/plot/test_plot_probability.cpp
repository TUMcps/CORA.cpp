// test_plot_probability - the densities of probabilistic zonotopes

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/plot.m
// CORA: contSet/@probZonotope/singleGenPlot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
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

/// The plane normal law with the generators g, without spread of the means.
ProbZonotope law(const Tensor &g) { return {Zonotope(vec({0.0, 0.0}), Tensor::zeros({0, 2})), g}; }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Figure fig;
    plot(fig, law(Tensor::eye(2)));
    check(fig.dimension == 3 && fig.layers()[0].faces.size() == 19 * 19, "the grid of the density");
    Figure ridge;
    plot_single_gen(ridge, law(Tensor({{1.0, 0.0}})));
    check(ridge.dimension == 3 && ridge.layers().size() == 2, "the line and the curtain");
    Figure mesh;
    plot_single_gen(mesh, law(Tensor({{1.0, 0.0}})), "mesh");
    check(mesh.layers().size() == 1, "the line alone");
    Figure line;
    plot_single_gen(line, {Zonotope(vec({0.0}), Tensor::zeros({0, 1})), Tensor({{1.0}})});
    check(line.dimension == 2 && line.layers().size() == 1, "one dimension");
    check(test::raises([&] { plot_single_gen(ridge, law(Tensor::eye(2)), "other"); },
                       Error::wrong_value),
          "an unknown type");
    ChecksScope off(false);
    plot(fig, law(Tensor::eye(2)));
    check(fig.layers().size() == 2, "with the checks off");
    return test::finish("plot probability");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
