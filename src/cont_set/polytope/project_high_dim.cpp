// project_high_dim - a polytope embedded in a larger space, as CORA's polytope.projectHighDim
//
// Coordinate j of the set becomes coordinate dims[j] of the N-dimensional space and the others are
// zero: the halfspaces are lifted and get the equalities x_k = 0 for the other coordinates, the
// vertices are padded with zeros. CORA's version for N = n permutes the columns of the rows by
// dims, the inverse of the placement it gives the vertices and the larger spaces; here both place
// coordinate j at dims[j] (docs/cora-differences.md). A repeated position is refused.
//
// Syntax:
//           Pres = P.project_high_dim(N, dims);
//
// Inputs:
//           N - the dimension of the space, N >= n
//           dims - the position of each coordinate (0-based, n distinct entries below N)
//
// Outputs:
//           Pres - the set in N dimensions, in the forms P holds
//
// See also: Polytope::lift, Polytope::project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/projectHighDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "global/blocks.h"

#include <algorithm>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows x_k = 0 of the coordinates that dims leaves out, as (rows, N) with the batch of like.
Tensor aux_zero_rows(const Tensor &like, int64_t N, const std::vector<int64_t> &dims) {
    std::vector<int64_t> missing;
    for (int64_t k = 0; k < N; ++k)
        if (std::find(dims.begin(), dims.end(), k) == dims.end()) missing.push_back(k);
    return identity_block(like, N).take(missing, -2);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::project_high_dim are wrong.
void aux_check_inputs(const Polytope &self, int64_t N, const std::vector<int64_t> &dims) {
    detail::check_project_high_dim(self.dim(), N, dims);
}

/// Raises if the inputs of Polytope::project_high_dim are wrong.
void aux_check_late(const std::vector<int64_t> &sorted) {
    if (!(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()))
        CORA_FAIL(Error::wrong_value, std::string("project_high_dim: a position is used twice"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::project_high_dim(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, N, dims);

    std::vector<int64_t> sorted = dims;
    std::sort(sorted.begin(), sorted.end());

    if (checks.on()) aux_check_late(sorted);

    Parts parts;
    parts.empty = empty_;
    if (is_h_rep()) {
        // lifted rows, and an equality for every coordinate that is new
        const Tensor zeros = aux_zero_rows(A_, N, dims);
        parts.A = priv_place(A_, N, dims, -1);
        parts.b = b_;
        parts.Ae = Tensor::concat({priv_place(Ae_, N, dims, -1), zeros}, -2);
        parts.be = Tensor::concat(
            {be_, zeros_block(zeros, zeros.shape()[zeros.ndim() - 2], 1).squeeze(-1)}, -1);
    }
    if (is_v_rep()) parts.V = priv_place(V_, N, dims, -1);
    return Polytope(std::move(parts));
}

Set Polytope::project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const {
    return project_high_dim(N, proj);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
