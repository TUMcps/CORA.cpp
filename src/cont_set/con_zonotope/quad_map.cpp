// quad_map - an enclosure of the image of constrained zonotopes under a quadratic map
//
//           z_i = x' Q[i] x   or   z_i = x1' Q[i] x2
//
// x, x1 are the points of cz and x2 those of cz2. A set with constraints is rescaled first
// ("iter"). For N factors the map of one set has the N squares, the N linear terms and the N(N-1)/2
// mixed terms as generators; the constraints stay on the linear block and the other factors are
// free. The map of two sets has the factors of cz2, of cz and their (N+1)(N2+1) - N2 - N - 1
// products, the constraints of both on their own factors.
//
// Syntax:
//           cZres = cz.quad_map(Q);
//           cZres = cz.quad_map(cz2, Q);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           cz2 - constrained zonotope of dimension n2, the second operand
//           Q - the matrices of the outputs: Q[i] is (n, n); for two sets (n, n2)
//
// Outputs:
//           cZres - a constrained zonotope with one dimension per matrix that encloses the image
//
// See also: cubic_map, rescale, Zonotope::quad_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The set rescaled to its factor ranges if it has constraints (rescale with "iter").
ConZonotope aux_rescaled(const ConZonotope &cz) {
    return cz.A().numel() == 0 ? cz : cz.rescale("iter");
}

/// [c G]: the center as the first column.
Tensor aux_full(const ConZonotope &cz) {
    return Tensor::concat({cz.c().expand_dims(-1), cz.generators().matrix_transpose()}, -1);
}

/// The output of the mixed map from M = [c1 G1]' Q [c2 G2]: the center M(0, 0), then the first
/// row, the first column and the rest in MATLAB's column-major order.
QuadRow aux_mixed_row(const Tensor &M) {
    const int64_t rows = M.shape()[M.ndim() - 2], cols = M.shape().back();
    const Tensor products = M.slice(-2, 1, rows).slice(-1, 1, cols);
    const Tensor first_column = M.slice(-1, 0, 1).slice(-2, 1, rows).matrix_transpose();
    return {M.slice(-2, 0, 1).slice(-1, 0, 1),
            Tensor::concat({M.slice(-2, 0, 1).slice(-1, 1, cols), first_column,
                            products.matrix_transpose().reshape(
                                priv_batch_shape(M, 1, (rows - 1) * (cols - 1)))},
                           -1)};
}

/// The set of the outputs: the centers and rows of generators stacked, the factor polytope F.
ConZonotope aux_outputs(const std::vector<QuadRow> &rows, const Polytope &F) {
    std::vector<Tensor> centers, generators;
    for (const QuadRow &row : rows) {
        centers.push_back(row.first);
        generators.push_back(row.second);
    }
    return {Tensor::concat(centers, -2).squeeze(-1),
            Tensor::concat(generators, -2).matrix_transpose(), F};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::quad_map are wrong.
void aux_check_inputs(const ConZonotope &self, const std::vector<Tensor> &Q) {
    const std::string problem = priv_quad_map_problem(Q, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::dimension_mismatch, "quad_map: " + problem);
    }
}

/// Raises if the inputs of ConZonotope::quad_map are wrong.
void aux_check_inputs(const ConZonotope &self, const std::vector<Tensor> &Q,
                      const ConZonotope &cz2) {
    const std::string problem = priv_quad_map_problem(Q, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::dimension_mismatch, "quad_map: " + problem);
    }
    priv_check_pair("quad_map", self, cz2, true);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::quad_map(const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Q);
    }

    // 1. the rescaled set
    const ConZonotope cz = aux_rescaled(*this);
    // 2. M = [c G]' Q [c G] for every output; the squares and mixed terms are its entries
    const Tensor full = aux_full(cz), full_t = full.matrix_transpose();
    // 3. number of generators
    const int64_t N = cz.nr_generators();
    // 4. the rows of the map
    std::vector<QuadRow> rows;
    // 5. room for every output
    rows.reserve(Q.size());
    // 6. one row per output
    for (const Tensor &Qi : Q) {
        rows.push_back(priv_quad_map_single_row(full_t.matmul(Qi).matmul(full), N));
    }
    // 7. the constraints sit on the linear block, between the N squares and the N(N-1)/2 products
    const int64_t width = N + N + N * (N - 1) / 2;
    return aux_outputs(rows, cz.factor_polytope().lift(width, priv_positions(N, N)));
}

ConZonotope ConZonotope::quad_map(const ConZonotope &cz2, const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Q, cz2);
    }

    // 1. the rescaled sets
    const ConZonotope first = aux_rescaled(*this), second = aux_rescaled(cz2);
    // 2. M = [c1 G1]' Q [c2 G2] for every output
    const Tensor full = aux_full(first), full2 = aux_full(second), full_t = full.matrix_transpose();
    // 3. numbers of generators
    const int64_t N1 = first.nr_generators(), N2 = second.nr_generators();
    // 4. the rows of the map
    std::vector<QuadRow> rows;
    // 5. room for every output
    rows.reserve(Q.size());
    // 6. one row per output
    for (const Tensor &Qi : Q) {
        rows.push_back(aux_mixed_row(full_t.matmul(Qi).matmul(full2)));
    }
    // 7. the constraints of cz2 sit on the first N2 factors and those of cz on the next N1
    const int64_t width = (N1 + 1) * (N2 + 1) - 1;
    // 8. the constraints
    const Polytope F = second.factor_polytope().lift(width).stack_rows(
        first.factor_polytope().lift(width, priv_positions(N2, N1)));
    // 9. the outputs
    return aux_outputs(rows, F);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
