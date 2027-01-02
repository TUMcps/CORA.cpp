// project_high_dim - a zonotope placed into a larger space
//
// A repeated entry of dims keeps the last state.
//
// Syntax:
//           R = Z.project_high_dim(N, dims);
//
// Inputs:
//           Z - a zonotope of dimension n
//           N - the dimension of the new space, N >= n
//           dims - the position in the new space of each state of Z, 0-based, in the order of Z
//
// Outputs:
//           R - the zonotope of dimension N whose state dims[i] is state i of Z and whose other
//             states are 0
//
// See also: lift, project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/projectHighDim_.m
// CORA: contSet/@contSet/projectHighDim.m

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

/// The entries of the center or generators (..., n) at the positions dims of N, zero elsewhere.
Tensor aux_embed(const Tensor &x, int64_t N, const std::vector<int64_t> &dims) {
    const int64_t n = x.size(-1);
    Shape zero_shape = x.shape();
    zero_shape.back() = 1;
    // the zero entry is entry n of the padded vectors; a position nobody maps to selects it
    std::vector<int64_t> source(N, n);
    for (int64_t i = 0; i < n; ++i) {
        source[dims[i]] = i;
    }
    return Tensor::concat({x, x.zeros_like(zero_shape)}, -1).take(source, -1);
}

/// What is wrong with N and the positions dims for a zonotope of dimension n, or "" if nothing.
std::string aux_problem(int64_t N, const std::vector<int64_t> &dims, int64_t n) {
    if (N < n) {
        return "the space of " + std::to_string(N) +
               " dimensions must not be smaller than the "
               "zonotope of " +
               std::to_string(n);
    }
    if (int64_t(dims.size()) != n) {
        return "one position per state is needed, got " + std::to_string(dims.size()) + " for " +
               std::to_string(n);
    }
    for (const int64_t d : dims) {
        if (d < 0 || d >= N) {
            return "the position " + std::to_string(d) + " is not in [0, " + std::to_string(N) +
                   ")";
        }
    }
    return "";
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::project_high_dim are wrong.
void aux_check_inputs(const Zonotope &self, int64_t N, const std::vector<int64_t> &dims,
                      int64_t elem_rank) {
    if (self.elem_rank() == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
    const std::string problem = aux_problem(N, dims, self.dim());
    if (!(problem.empty() && elem_rank == 1)) {
        CORA_FAIL(Error::wrong_value, problem);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::project_high_dim(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, dims, elem_rank_);
    }

    // 1. zonotope: center and generators embedded in N dimensions
    return priv_keep_ids({aux_embed(c_, N, dims), aux_embed(G_, N, dims)}, *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
