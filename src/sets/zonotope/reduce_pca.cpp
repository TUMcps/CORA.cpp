// reduce_pca - the reduction to the box of the principal axes of the generators
//
// A zonotope with more than n * order nonzero generators keeps the n (order - 1) generators that
// cost the most to box; the others become the box in their principal axes: the axes are the left
// singular vectors of G G' (the covariance of the points [G, -G] up to its scale), the generators
// the box of G in them, rotated back. With at most n * order nonzero generators the zonotope
// stays. The center stays. The computed axes U are orthogonal only up to rounding: with q_k the
// row sum of |1 - U' U| each half-width r_k is widened by q_k 2 max(r), which keeps the box outer
// (for every U); axes with a q_k above 1/2 leave the zonotope as it is.
//
// Syntax:
//           Zred = Z.reduce_pca();
//           Zred = Z.reduce_pca(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope with at most n * order generators that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_adaptive
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.
//    [2] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.
//    [3] C. Combastel. "A state bounding observer based on zonotopes", ECC 2003.
//    [4] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [5] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [6] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reducePCA.m
// CORALean: ContSet/Zonotope/Float/Operations/ReducePCA.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_pca are wrong.
void aux_check_inputs(const Tensor &c, const Tensor &G, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(c.ndim() == 1 && G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

/// The half-widths r of the rows of G along the axes U, widened by q times twice the largest, q the
/// row sums of |1 - U' U|; none if a q is above 1/2.
std::optional<Tensor> aux_half_widths(const Tensor &G, const Tensor &U) {
    // the reach of the generators along every axis
    const Tensor r = G.matmul(U).abs().sum(-2);
    // how far the axes are from orthogonal
    const Tensor gram = U.matrix_transpose().matmul(U);
    const Tensor q = (gram.eye_like() - gram).abs().sum(-1);
    if (!(q.max().item() <= 0.5)) {
        return std::nullopt;
    }
    // the widened half-widths
    const Tensor B = r.max(-1, true);
    return (r + q.multiply(B + B)).expand_dims(-1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_pca(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, G_, order);
    }

    // 1. the nonzero generators
    Tensor G = priv_nonzero_generators(G_);
    // 2. with at most n * order of them nothing is reduced
    if (G.size(0) <= order * dim()) {
        return *this;
    }
    // 3. a higher order keeps the generators that cost the most to box, G are the others
    Tensor kept = G.take(std::vector<int64_t>{}, -2);
    // 4. which generators those are
    if (order > 1) {
        std::tie(kept, G) = priv_picked_generators(G_, order);
    }
    // 5. the axes: the covariance of the points [G, -G] has them; its scale does not matter
    const Tensor U = G.matrix_transpose().matmul(G).svd()[0];
    // 6. the half-widths along the axes
    const std::optional<Tensor> widths = aux_half_widths(G, U);
    // 7. the kept generators and U diag(box) as rows diag(box) U'; poor axes leave the set as is
    return widths ? priv_copied_ids(
                        Zonotope(c_, Tensor::concat(
                                         {kept, widths->diag().matmul(U.matrix_transpose())}, -2)),
                        *this, kept.size(0))
                  : *this;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
