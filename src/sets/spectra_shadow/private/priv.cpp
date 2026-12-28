// priv - the matrices of a linear matrix inequality: rows, blocks and more variables
//
// A row r beta <= b is the 1 x 1 block b - r beta; blocks on a diagonal hold together.
//
// Syntax:
//           Tensor A = priv_rows(b, R);
//           Tensor A = priv_equalities(b, R);
//           Tensor A = priv_blocks({A1, A2});
//           Tensor A = priv_with_variables(A1, before, after);
//           priv_refuse(operation);
//
// Inputs:
//           b - the right-hand sides (r)
//           R - the coefficients (r, m)
//           A1 - the matrices of an inequality in m variables
//           A2 - those of another one in the same variables
//           before - the number of new variables before those of A1
//           after - the number of new variables after them
//           operation - the name of an operation that needs a semidefinite program
//
// Outputs:
//           A - the matrices (m + 1, k, k)
//
// See also: SpectraShadow::intersect, SpectraShadow::plus

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/private/priv_getCoeffMatrices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/spectra_shadow/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_rows(const Tensor &b, const Tensor &R) {
    // 1. without a row the matrix 1, which holds
    if (b.size(0) == 0) {
        const Tensor one = b.full_like({1, 1, 1}, 1.0);
        return Tensor::concat({one, b.zeros_like({R.size(1), 1, 1})}, 0);
    }
    // 2. b on the diagonal of A_0, minus the columns of R on those of the others
    const Tensor rows = Tensor::concat({b.expand_dims(0), R.matrix_transpose() * -1.0}, 0);
    return rows.expand_dims(-1).diag();
}

Tensor priv_equalities(const Tensor &b, const Tensor &R) {
    // 1. both signs as rows
    return priv_rows(Tensor::concat({b, b * -1.0}, 0), Tensor::concat({R, R * -1.0}, 0));
}

Tensor priv_blocks(const std::vector<Tensor> &parts) {
    // 1. the size of the matrices
    int64_t k = 0;
    // 2. summed over the parts
    for (const Tensor &A : parts) {
        k += A.size(1);
    }
    // 3. the rows of every part, with zeros left and right of it
    std::vector<Tensor> rows;
    int64_t left = 0;
    // 4. one part after the other
    for (const Tensor &A : parts) {
        const int64_t m = A.size(0), own = A.size(1);
        rows.push_back(Tensor::concat(
            {A.zeros_like({m, own, left}), A, A.zeros_like({m, own, k - left - own})}, 2));
        left += own;
    }
    // 5. on top of each other
    return Tensor::concat(rows, 1);
}

Tensor priv_with_variables(const Tensor &A, int64_t before, int64_t after) {
    // 1. zero matrices after A_0 and at the end
    const int64_t m = A.size(0), k = A.size(1);
    return Tensor::concat({A.slice(0, 0, 1), A.zeros_like({before, k, k}), A.slice(0, 1, m),
                           A.zeros_like({after, k, k})},
                          0);
}

void priv_refuse(const std::string &operation) {
    // 1. by its name
    CORA_FAIL(Error::not_supported, "SpectraShadow." + operation +
                                        " needs a semidefinite program, and there is no solver "
                                        "for it");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
