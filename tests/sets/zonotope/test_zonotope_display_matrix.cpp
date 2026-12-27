// test_zonotope_display_matrix - display, printed code and plots of the matrix sets
//
// The text names the matrices, the printed code calls the factory, a matrix zonotope is drawn as
// its stacked zonotope, an interval matrix by its corners.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/display.m
// CORA: matrixSet/@matZonotope/getPrintSetInfo.m
// CORA: matrixSet/@matZonotope/plot.m
// CORA: matrixSet/@intervalMatrix/plot.m
// CORA: matrixSet/@matrixSet/printSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The 2 x 3 matrix zonotope with center 0 and two generators.
Zonotope aux_zonotope() {
    return Zonotope::matrix(
        Tensor::zeros({2, 3}),
        Tensor::from_data({1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1}, Shape{2, 2, 3}));
}

/// The interval matrix [-1, 2] x [0, 1] as one row.
Interval aux_interval() { return Interval::matrix(Tensor({{-1.0, 0.0}}), Tensor({{2.0, 1.0}})); }

/// Text and printed code.
void aux_text() {
    check(aux_zonotope().display().find("matrices") != std::string::npos, "display");
    check(print(aux_zonotope().record()).find("Zonotope::matrix(") != std::string::npos,
          "printed code builds a matrix zonotope");
    check(print(aux_interval().record()).find("Interval::matrix(") != std::string::npos,
          "printed code builds an interval matrix");
    check(print(Polytope::matrix(Tensor::zeros({1, 2, 2})).record()).find("Polytope::matrix(") !=
              std::string::npos,
          "printed code builds a matrix polytope");
}

/// The plots.
void aux_plots() {
    plotting::Figure fig;
    plotting::plot(fig, aux_zonotope(), {0, 3}, {});
    plotting::plot(fig, aux_zonotope().stacked(), {0, 3}, {});
    check(fig.layers().size() == 2 && fig.layers()[0].polygons == fig.layers()[1].polygons,
          "a matrix zonotope plots as its stacked zonotope");
    plotting::plot(fig, aux_interval().mat_polytope(), {0, 1}, {});
    check(fig.layers().size() == 3, "an interval matrix is drawn by its corners");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_text();
        aux_plots();
    });
    return test::finish("zonotope display_matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
