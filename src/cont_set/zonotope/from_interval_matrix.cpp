// from_interval_matrix - an interval matrix as a matrix zonotope
//
// The center is the center matrix; generator k is the radius of entry k (column-major) times the
// matrix with a one there: one generator per entry.
//
// Syntax:
//           Zonotope M = Zonotope::from_interval_matrix(A);
//
// Inputs:
//           A - an interval matrix: an Interval with matrix bounds (..., rows, cols)
//
// Outputs:
//           M - the same set of matrices, a matrix zonotope with rows * cols generators
//
// See also: Zonotope::matrix, interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: matrixSet/@intervalMatrix/matZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::from_interval_matrix are wrong.
void aux_check_inputs(const Interval &A) {
    // an empty interval has no members, a matrix zonotope always has its center
    if (!(!A.is_empty())) {
        CORA_FAIL(Error::not_supported, "from_interval_matrix: the empty interval of the shape " +
                                            shape_text(A.inf().shape()) +
                                            " has no matrix zonotope");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The one-hot generator matrices of an n x m matrix, row-major (n m, n, m): generator j n + i has
/// a one at (i, j).
std::vector<double> aux_unit_matrices(int64_t n, int64_t m) {
    const int64_t h = n * m;
    std::vector<double> ones(std::size_t(h * h), 0.0);
    for (int64_t j = 0; j < m; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            ones[std::size_t(((j * n + i) * n + i) * m + j)] = 1.0;
        }
    }
    return ones;
}

/// The radius r (..., n, m) with a generator axis of length one in front of its matrix, to
/// broadcast over the generators.
Tensor aux_with_generator_axis(const Tensor &r) {
    Shape shape;
    for (int64_t d = 0; d + 2 < r.ndim(); ++d) {
        shape.push_back(r.shape()[std::size_t(d)]);
    }
    shape.push_back(1);
    shape.push_back(r.shape()[std::size_t(r.ndim() - 2)]);
    shape.push_back(r.shape()[std::size_t(r.ndim() - 1)]);
    return r.reshape(shape);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::from_interval_matrix(const Interval &A) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A);
    }

    // 1. center
    const Tensor C = A.center();
    // 2. radius: the larger distance from the center to a bound, as the center absorbs rounding
    const Tensor r = (A.inf() - C).abs().maximum((A.sup() - C).abs());
    // 3. matrix size, and number of generators
    const int64_t n = A.inf().size(-2), m = A.inf().size(-1), h = n * m;
    // 4. the one-hot generator matrices
    const std::vector<double> ones = aux_unit_matrices(n, m);
    // 5. zonotope: each entry of the radius on its generator
    return matrix(C, Tensor::like(r, ones, {h, n, m}).multiply(aux_with_generator_axis(r)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
