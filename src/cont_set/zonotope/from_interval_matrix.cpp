// from_interval_matrix - an interval matrix as a matrix zonotope, as CORA's matZonotope
//
// The center is the center matrix; generator k is the radius of the entry k (column-major) times
// the matrix with a one there: one generator per entry.
//
// Syntax:
//           Zonotope M = Zonotope::from_interval_matrix(A);
//
// Inputs:
//           A - interval matrix: an Interval of matrix bounds (..., rows, cols)
//
// Outputs:
//           M - the same set of matrices, with rows * cols generators
//
// See also: Zonotope::matrix, interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   17-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: matrixSet/@intervalMatrix/matZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::from_interval_matrix are wrong.
void aux_check_inputs(const Interval &A) {
    // an empty interval has no members, a matrix zonotope always has its center
    if (!(!A.is_empty()))
        CORA_FAIL(Error::not_supported, "from_interval_matrix: the empty interval of the shape " +
                                            shape_text(A.inf().shape()) +
                                            " has no matrix zonotope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::from_interval_matrix(const Interval &A) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(A);

    // the radius is the larger distance from the center to a bound, as the center absorbs rounding
    const Tensor C = A.center();
    const Tensor r = (A.inf() - C).abs().maximum((A.sup() - C).abs());
    const int64_t n = A.inf().size(-2), m = A.inf().size(-1), h = n * m;
    // the one-hot generator matrices: generator j n + i has a one at (i, j)
    std::vector<double> ones(std::size_t(h * h), 0.0);
    for (int64_t j = 0; j < m; ++j)
        for (int64_t i = 0; i < n; ++i) ones[std::size_t(((j * n + i) * n + i) * m + j)] = 1.0;
    // the radius gets a generator axis of length one to broadcast over
    Shape shape;
    for (int64_t d = 0; d + 2 < r.ndim(); ++d) shape.push_back(r.shape()[std::size_t(d)]);
    shape.push_back(1);
    shape.push_back(n);
    shape.push_back(m);
    return matrix(C, Tensor::like(r, ones, {h, n, m}).multiply(r.reshape(shape)));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
