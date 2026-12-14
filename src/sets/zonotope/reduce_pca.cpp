// reduce_pca - the reduction to the box of the principal axes of the generators
//
// A zonotope with more nonzero generators than dimensions becomes the box of its generators in
// their principal axes: the axes are the left singular vectors of G G' (the covariance of the
// points [G, -G] up to its scale), the generators the box of G in them, rotated back. With at most
// n nonzero generators the zonotope stays. The center stays.
//
// Syntax:
//           Zred = Z.reduce_pca();
//
// Inputs:
//           Z - a zonotope of dimension n
//
// Outputs:
//           Zred - a zonotope with at most n generators that contains Z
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reducePCA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The indices of the nonzero generators, the rows of G.
std::vector<int64_t> aux_nonzero_rows(const Tensor &G) {
    const std::vector<double> size = G.abs().sum(-1).data();
    std::vector<int64_t> keep;
    for (std::size_t j = 0; j < size.size(); ++j) {
        if (size[j] > 0) {
            keep.push_back(int64_t(j));
        }
    }
    return keep;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_pca are wrong.
void aux_check_inputs(const Tensor &c, const Tensor &G) {
    if (!(c.ndim() == 1 && G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_pca() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, G_);
    }

    // 1. the nonzero generators
    const std::vector<int64_t> keep = aux_nonzero_rows(G_);
    // 2. with at most n of them nothing is reduced
    if (int64_t(keep.size()) <= dim()) {
        return *this;
    }
    // 3. the rows of the kept generators
    const Tensor G = G_.take(keep, -2);
    // 4. the axes: the covariance of the points [G, -G] has them; its scale does not matter
    const Tensor U = G.matrix_transpose().matmul(G).svd()[0];
    // 5. the box of the generators in those axes
    const Tensor box = G.matmul(U).abs().sum(-2).expand_dims(-1);
    // 6. zonotope: the generators U diag(box) as rows diag(box) U'
    return {c_, box.diag().matmul(U.matrix_transpose())};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
