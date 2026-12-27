// test_polytope_stacked - a matrix polytope as the polytope of its stacked matrices
//
// Column by column by hand, the plot of the stacked entries and the refused input.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/polytope.m
// CORA: matrixSet/@matPolytope/plot.m
// CORA: matrixSet/@matPolytope/representsa.m
// PROPERTY: matrixSet/@matPolytope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The two matrices [1 2; 0 1] and [1 3; -1 2] of CORA's example.
Polytope aux_example() {
    return Polytope::matrix(Tensor::from_data({1, 2, 0, 1, 1, 3, -1, 2}, Shape{2, 2, 2}));
}

/// p random matrices (p, r, c) of entries in [-1, 1].
Tensor aux_random(Rng &rng, int64_t p, int64_t r, int64_t c) {
    std::vector<double> values(static_cast<std::size_t>(p * r * c));
    rng.uniform(values.data(), values.size(), -1.0, 1.0);
    return Tensor::from_data(values, Shape{p, r, c});
}

/// The vertices are stacked column by column.
void aux_columns() {
    const Polytope A = aux_example();
    check(A.stacked().elem_rank() == 1 &&
              close(A.stacked().V(), Tensor({{1, 0, 2, 1}, {1, -1, 3, 2}})),
          "stacked columns");
    // a random set holds its stacked vertices
    Rng rng(2);
    const Polytope R = Polytope::matrix(aux_random(rng, 3, 2, 3));
    const Tensor first = R.vertex_matrices().slice(0, 0, 1).squeeze(0);
    const Tensor x = first.matrix_transpose().reshape({1, 6}).squeeze(0);
    check(R.stacked().contains(x, "exact", 1e-9).all(), "the stacked set");
    check(raises([&] { R.stacked().stacked(); }, Error::not_supported), "a polytope of vectors");
}

/// A matrix polytope plots its stacked entries.
void aux_plot() {
    plotting::Figure fig;
    plotting::plot(fig, aux_example(), {0, 2}, {});
    plotting::plot(fig, aux_example().stacked(), {0, 2}, {});
    check(fig.layers().size() == 2 && fig.layers()[0].polygons == fig.layers()[1].polygons,
          "the plot of the stacked set");
}

/// representsa of the matrix polytope is that of its stacked entries, with the converted set.
void aux_representsa() {
    check(!aux_example().stacked().representsa("point"), "two matrices are not a point");
    const Polytope one = Polytope::matrix(Tensor::from_data({1, 2, 0, 1}, Shape{1, 2, 2}));
    check(one.stacked().representsa("point"), "one matrix is a point");
    check(one.stacked().representsa_as("point").has_value(), "the point as a set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_columns();
        aux_plot();
        aux_representsa();
    });
    ChecksScope off(false);
    check(aux_example().stacked().dim() == 4, "the same with the checks off");
    return test::finish("polytope stacked");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
