// project_high_dim - a polytope embedded in a larger space
//
// Coordinate j of the set becomes coordinate dims[j] of the N-dimensional space and the others are
// zero: the halfspaces are lifted and get the equalities x_k = 0 for the other coordinates, the
// vertices are padded with zeros. For N = n the MATLAB function permutes the columns of the rows by
// the inverse of the placement it gives the vertices; both place coordinate j at dims[j] here
// (docs/cora-differences.md). A repeated position is Error::wrong_value.
//
// Syntax:
//           Pres = P.project_high_dim(N, dims);
//
// Inputs:
//           P - polytope of dimension n
//           N - the dimension of the space, N >= n
//           dims - the position of each coordinate (0-based, n distinct entries below N)
//
// Outputs:
//           Pres - the set in N dimensions, in the forms P holds
//
// See also: Polytope::lift, Polytope::project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/projectHighDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/blocks.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tuple>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows x_k = 0 of the coordinates that dims leaves out, as (rows, N) with the batch of like.
Tensor aux_zero_rows(const Tensor &like, int64_t N, const std::vector<int64_t> &dims) {
    std::vector<int64_t> missing;
    for (int64_t k = 0; k < N; ++k) {
        if (std::find(dims.begin(), dims.end(), k) == dims.end()) {
            missing.push_back(k);
        }
    }
    return identity_block(like, N).take(missing, -2);
}


// Steps -------------------------------------------------------------------------------------------

/// The halfspaces (A, b, Ae, be) in N dimensions: the lifted rows, and an equality for every
/// coordinate that is new.
std::tuple<Tensor, Tensor, Tensor, Tensor> aux_lifted(const Polytope &P, int64_t N,
                                                      const std::vector<int64_t> &dims) {
    const Tensor zeros = aux_zero_rows(P.A(), N, dims);
    return {priv_place(P.A(), N, dims, -1), P.b(),
            Tensor::concat({priv_place(P.Ae(), N, dims, -1), zeros}, -2),
            Tensor::concat(
                {P.be(), zeros_block(zeros, zeros.shape()[zeros.ndim() - 2], 1).squeeze(-1)}, -1)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::project_high_dim are wrong.
void aux_check_inputs(const Polytope &self, int64_t N, const std::vector<int64_t> &dims) {
    detail::check_project_high_dim(self.dim(), N, dims);
    std::vector<int64_t> sorted = dims;
    std::sort(sorted.begin(), sorted.end());
    if (!(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end())) {
        CORA_FAIL(Error::wrong_value, std::string("project_high_dim: a position is used twice"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::project_high_dim(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, dims);
    }

    // 1. the parts of the lifted set
    Parts parts;
    // 2. emptiness stays
    parts.empty = empty_;
    // 3. the halfspaces
    if (is_h_rep()) {
        std::tie(parts.A, parts.b, parts.Ae, parts.be) = aux_lifted(*this, N, dims);
    }
    // 4. the vertices
    if (is_v_rep()) {
        parts.V = priv_place(V_, N, dims, -1);
    }
    // 5. the lifted polytope
    return Polytope(std::move(parts));
}

Set Polytope::project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. lift
    return project_high_dim(N, proj);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
