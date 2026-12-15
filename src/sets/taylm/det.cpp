// det - the determinant of a square matrix of Taylor models
//
// The Laplace expansion along the first row, det A = sum_j (-1)^j A[0][j] det(A without row 0 and
// column j), recursively down to a single model, whose determinant is the model itself. It takes
// n! products, so it serves small matrices. The rows hold models of the same
// variables (Error::dimension_mismatch), as many as there are rows, at least one.
//
// Syntax:
//           D = Taylm::det(A);
//
// Inputs:
//           A - the rows of a square matrix of models over the same variables
//
// Outputs:
//           D - the determinant, a model over their variables, an enclosure
//
// Guarantee: outer
//
// See also: trace, prod, times

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/det.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_check_list.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrix A without its first row and its column j.
std::vector<std::vector<Taylm>> aux_minor(const std::vector<std::vector<Taylm>> &A, std::size_t j) {
    std::vector<std::vector<Taylm>> out;
    for (std::size_t i = 1; i < A.size(); ++i) {
        std::vector<Taylm> row;
        for (std::size_t k = 0; k < A.size(); ++k) {
            if (k != j) {
                row.push_back(A[i][k]);
            }
        }
        out.push_back(row);
    }
    return out;
}

/// The determinant by the Laplace expansion along the first row.
Taylm aux_det(const std::vector<std::vector<Taylm>> &A) {
    if (A.size() == 1) {
        return A[0][0];
    }
    // the terms of the first row with alternating signs
    Taylm out = A[0][0].times(aux_det(aux_minor(A, 0)));
    for (std::size_t j = 1; j < A.size(); ++j) {
        const Taylm term = A[0][j].times(aux_det(aux_minor(A, j)));
        out = j % 2 == 0 ? out.plus(term) : out.minus(term);
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::det are wrong.
void aux_check_inputs(const std::vector<std::vector<Taylm>> &A) { priv_check_list(A); }

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::det(const std::vector<std::vector<Taylm>> &A) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A);
    }

    // 1. the Laplace expansion along the first row
    return aux_det(A);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
