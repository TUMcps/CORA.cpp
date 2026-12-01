// underapproximate - vertices of a zonotope in given directions, an inner approximation
//
// The default is the generators if there are at least as many as dimensions, else
// dominant_directions (not for a batch). The vertices lie in Z, and so does their convex hull.
//
// Syntax:
//           V = Z.underapproximate();   V = Z.underapproximate(S_rows);
//
// Inputs:
//           S_rows - directions as rows (k, n); default: the generators, else dominant_directions
//
// Outputs:
//           V - (..., 2k, n): the vertices c + sum_j sign(s_i' g_j) g_j and c - the sum, per s_i
//
// See also: dominant_directions, vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/underapproximate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::underapproximate are wrong.
void aux_check_inputs(const Tensor &G, int64_t n) {
    // more generators than dimensions: the nested dominant_directions does not check
    if (!(G.matrix_transpose().ndim() == 2))
        CORA_FAIL(
            Error::not_supported,
            std::string("underapproximate: the default directions are chosen per zonotope; it "
                        "supports a single zonotope, not a batch"));
    // the nonzero generators must span the space
    const int64_t nonzero = int64_t(G.matrix_transpose()
                                        .detach()
                                        .not_equal(G.matrix_transpose().zeros_like())
                                        .any(-2)
                                        .count_nonzero(-1)
                                        .item());
    if (!(nonzero >= n))
        CORA_FAIL(Error::degenerate_set, "underapproximate: " + std::to_string(nonzero) +
                                             " nonzero generators span fewer "
                                             "than the " +
                                             std::to_string(n) + " dimensions of the zonotope");
}

/// Raises if the inputs of Zonotope::underapproximate are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &S_rows) {
    if (!(S_rows.ndim() == 2 && S_rows.shape()[1] == self.dim()))
        CORA_FAIL(Error::dimension_mismatch,
                  "underapproximate: the directions must be a matrix (k, " +
                      std::to_string(self.dim()) + "), one per row, got the shape " +
                      shape_text(S_rows.shape()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::underapproximate() const {
    // check inputs
    InputChecks checks;

    const int64_t n = dim(), m = nr_generators();
    if (m <= n) return underapproximate(G_);

    if (checks.on()) aux_check_inputs(G_, n);

    // the dominant directions are columns (n, n); the directions here are rows
    return underapproximate(dominant_directions().matrix_transpose());
}

Tensor Zonotope::underapproximate(const Tensor &S_rows) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, S_rows);

    // CORA's columns of the directions (n, k)
    const Tensor S = S_rows.matrix_transpose();
    // sign(s_i' g_j) for every direction and generator, (..., k, m)
    const Tensor signs = S.matrix_transpose().matmul(G_.matrix_transpose()).sign();
    const Tensor offset = G_.matrix_transpose().matmul(signs.matrix_transpose()); // (..., n, k)
    const Tensor both = Tensor::stack({c_.expand_dims(-1) + offset, c_.expand_dims(-1) - offset},
                                      int(offset.ndim()));
    Shape shape = offset.shape();
    shape.back() *= 2;
    // columns 2i, 2i + 1: the vertex and its mirror image; as rows (..., 2k, n)
    return both.reshape(shape).matrix_transpose();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
