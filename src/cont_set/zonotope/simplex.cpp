// simplex - a simplex that contains a zonotope
//
// The regular simplex whose facet normals are the directions from the centroid away from its
// vertices (a Gram-Schmidt basis orthogonal to (1, ..., 1)), pushed out to the support function of
// the zonotope on every facet. Facet i is opposite vertex i. Not a batch.
//
// Syntax:
//           P = Z.simplex();
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//
// Outputs:
//           P - the polytope {x | A x <= b} with n + 1 halfspaces: a simplex that contains Z
//
// See also: Zonotope::support_function

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/simplex.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/gram_schmidt.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::simplex are wrong.
void aux_check_inputs(const Tensor &c) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("simplex: it supports a single zonotope, not a batch"));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The outer normals of a regular simplex of n dimensions, row-major (n + 1, n): the basis
/// orthogonal to the ones vector; column j of its remainder is vertex j, and facet j is opposite to
/// it.
std::vector<double> aux_simplex_normals(int64_t n) {
    const Rows B = gram_schmidt(Row(std::size_t(n + 1), 1.0));
    std::vector<double> normals(std::size_t((n + 1) * n));
    for (int64_t j = 0; j <= n; ++j) {
        double norm = 0.0;
        for (int64_t k = 0; k < n; ++k) {
            norm += B[std::size_t(k + 1)][std::size_t(j)] * B[std::size_t(k + 1)][std::size_t(j)];
        }
        norm = std::sqrt(norm);
        // the outer normal points away from the vertex
        for (int64_t k = 0; k < n; ++k) {
            normals[std::size_t(j * n + k)] = -B[std::size_t(k + 1)][std::size_t(j)] / norm;
        }
    }
    return normals;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Zonotope::simplex() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_);
    }

    // 1. dimension
    const int64_t n = dim();
    // 2. normals of the facets of a regular simplex
    const std::vector<double> normals = aux_simplex_normals(n);
    // 3. the normals as a matrix
    const Tensor A = Tensor::like(c_.expand_dims(-1), normals, {n + 1, n});
    // 4. polytope: the offsets on columns, then the polytope's vector (m)
    return {A,
            (A.matmul(c_.expand_dims(-1)) + A.matmul(G_.matrix_transpose()).abs_sum()).squeeze(-1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
