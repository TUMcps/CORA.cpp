// quad_map - an enclosure of a quadratic map of zonotopes
//
// Output i is x' Q[i] x, or x1' Q[i] x2 for the zonotopes Z and Z2. For N generators the single map
// has the center x0' Q x0, the N squares halved and the N(N + 1)/2 mixed terms as generators; the
// mixed map has the (N + 1)(N2 + 1) - 1 products. With at most one nonzero Q the generators are one
// box generator, else those that are not zero.
//
// Syntax:
//           Zres = Z.quad_map(Q);
//           Zres = Z.quad_map(Z2, Q);
//
// Inputs:
//           Z - a zonotope of dimension n
//           Z2 - a zonotope of dimension n
//           Q - the matrices of the outputs, Q[i] (n, n); a matrix zonotope entry is not supported
//
// Outputs:
//           Zres - a zonotope with one dimension per matrix that contains the image
//
// Guarantee: outer
//
// See also: cubic_map, linear_map
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@zonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Shapes and checks -------------------------------------------------------------------------------

/// [c G]': the center as the first row, then the generator rows.
Tensor aux_full_rows(const Zonotope &Z) {
    return Tensor::concat({Z.center().expand_dims(-2), Z.generators()}, -2);
}

/// Whether any entry of the matrix is nonzero.
bool aux_nonempty(const Tensor &Q) { return Q.abs().sum().item() != 0; }


// The rows of the outputs -------------------------------------------------------------------------

/// The mixed map from M = [c1 G1]' Q [c2 G2]: the entries in MATLAB's column-major order, the
/// first one is the center.
QuadRow aux_mixed_row(const Tensor &M) {
    const int64_t width = M.shape()[M.ndim() - 2] * M.shape().back();
    const Tensor all = M.matrix_transpose().reshape(priv_batch_shape(M, 1, width));
    return {all.slice(-1, 0, 1), all.slice(-1, 1, width)};
}

/// The zonotope of the outputs: row_of(Q[i]) for a nonzero Q[i], else a zero center and row.
template <class F>
Zonotope aux_outputs(const Tensor &like, int64_t width, const std::vector<Tensor> &Q, F row_of) {
    std::vector<Tensor> centers, rows;
    int nonempty = 0;
    for (const Tensor &M : Q) {
        const bool used = aux_nonempty(M);
        nonempty += used ? 1 : 0;
        QuadRow row = used ? row_of(M)
                           : QuadRow{like.zeros_like(priv_batch_shape(like, 1, 1)),
                                     like.zeros_like(priv_batch_shape(like, 1, width))};
        centers.push_back(row.first);
        rows.push_back(row.second);
    }
    const Tensor c = Tensor::concat(centers, -2), G = Tensor::concat(rows, -2);
    // the outputs are columns (..., k, 1) and (..., k, width); as a center and generator rows
    if (nonempty <= 1) {
        return {c.squeeze(-1), G.abs_sum().matrix_transpose()};
    }
    return Zonotope(c.squeeze(-1), G.matrix_transpose()).compact("zeros", 0.0);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for a matrix zonotope.
void aux_check_vectors(const Zonotope &self) {
    if (self.elem_rank() == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
}

/// Raises if the inputs of Zonotope::quad_map are wrong.
void aux_check_inputs(const Zonotope &self, const std::vector<Tensor> &Q) {
    const std::string problem = priv_quad_map_problem(Q, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::dimension_mismatch, problem);
    }
}

/// Raises if the inputs of Zonotope::quad_map are wrong.
void aux_check_inputs(const Zonotope &self, const std::vector<Tensor> &Q, const Zonotope &Z2) {
    const std::string problem = priv_quad_map_problem(Q, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::dimension_mismatch, problem);
    }
    if (!(Z2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::quad_map(const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        aux_check_inputs(*this, Q);
    }

    // 1. center and generators as rows, and as columns
    const Tensor full_t = aux_full_rows(*this), full = full_t.matrix_transpose();
    // 2. number of generators
    const int64_t N = nr_generators();
    // 3. M = [c G]' Q [c G] for every output; the squares and mixed terms are its entries
    return priv_untied(aux_outputs(full, N + N * (N + 1) / 2, Q,
                                   [&](const Tensor &Qi) {
                                       return priv_quad_map_single_row(
                                           full_t.matmul(Qi).matmul(full), N);
                                   }),
                       has_ids());
}

Zonotope Zonotope::quad_map(const Zonotope &Z2, const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        aux_check_inputs(*this, Q, Z2);
    }

    // 1. center and generators of both as rows, and of each as columns
    const Tensor full_t = aux_full_rows(*this), full = full_t.matrix_transpose(),
                 full2 = aux_full_rows(Z2).matrix_transpose();
    // 2. number of generators of the output: the products
    const int64_t width = (nr_generators() + 1) * (Z2.nr_generators() + 1) - 1;
    // 3. M = [c G]' Q [c2 G2] for every output; its entries in column-major order are the products
    return priv_untied(aux_outputs(full, width, Q,
                                   [&](const Tensor &Qi) {
                                       return aux_mixed_row(full_t.matmul(Qi).matmul(full2));
                                   }),
                       has_ids() || Z2.has_ids());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
