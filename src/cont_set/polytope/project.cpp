// project - the projection of a polytope onto some dimensions
//
// Vertices are selected (V(dims, :), also for repeated dimensions and in a batch). Halfspaces are
// projected by Fourier-Motzkin elimination of the other coordinates, with the rows normalized and
// compacted after every step; for two dimensions of a bounded set the result is the same set. A
// repeated dimension of a halfspace set is Error::not_supported. Not a batch for halfspaces.
//
// Syntax:
//           Pres = P.project(dims);
//
// Inputs:
//           P - polytope of dimension n
//           dims - the dimensions to keep (0-based), in the order of the result
//
// Outputs:
//           Pres - the projection; a vertex set stays a vertex set
//
// See also: Polytope::lift, Polytope::project_high_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dimensions 0, ..., n - 1 in order.
std::vector<int64_t> aux_all_dims(int64_t n) {
    std::vector<int64_t> all(static_cast<std::size_t>(n));
    std::iota(all.begin(), all.end(), int64_t{0});
    return all;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::project are wrong.
void aux_check_inputs(const Polytope &self, const std::vector<int64_t> &dims) {
    if (!(!dims.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("project: name at least one dimension, e.g. {0, 1}"));
    }
    for (const int64_t d : dims) {
        if (!(d >= 0 && d < self.dim())) {
            CORA_FAIL(Error::wrong_value, "project: the dimension " + std::to_string(d) +
                                              " is outside 0.." + std::to_string(self.dim() - 1) +
                                              " (dimensions are 0-based)");
        }
    }
    // the halfspaces cannot repeat a dimension (the vertices can)
    std::vector<int64_t> sorted = dims;
    std::sort(sorted.begin(), sorted.end());
    if (!(self.is_v_rep() || std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end())) {
        CORA_FAIL(Error::not_supported,
                  std::string("project: a repeated dimension is not supported for "
                              "halfspaces"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::project(const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dims);
    }

    // 1. all dimensions in order: the set itself
    if (dims == aux_all_dims(dim())) {
        return *this;
    }
    // 2. the vertices
    if (is_v_rep()) {
        return Polytope(V_.take(dims, -1));
    }
    // 3. the halfspaces projected
    const std::optional<HostH> projected = priv_project_h(priv_host_h(constraints()), dims);
    // 4. no point: empty
    if (!projected) {
        return empty(int64_t(dims.size()));
    }
    // 5. the rows
    const Constraints C = priv_tensors_h(A_, *projected);
    // 6. the polytope
    return {C.A, C.b, C.Ae, C.be};
}

Set Polytope::project_impl(const std::vector<int64_t> &dims) const { return project(dims); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
