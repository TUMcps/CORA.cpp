// priv_check_list - the checks of a list and of a square matrix of Taylor models
//
// A list holds at least one model (Error::wrong_value), and all its models range over the same
// variables (Error::dimension_mismatch). A matrix is a list of rows: it has as many rows as each
// row has models (Error::dimension_mismatch), at least one. They are called by sum, prod, det and
// trace, only when the checks are on.
//
// Syntax:
//           priv_check_list(T);
//           priv_check_list(A);
//
// Inputs:
//           T - the models of a list
//           A - the rows of a matrix of models
//
// Outputs:
//           error - Error::wrong_value or Error::dimension_mismatch, else nothing
//
// See also: sum, prod, det, trace

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's arrays of taylm objects have their shape from MATLAB

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/taylm/private/priv_check_list.h"
#include "cora/global/error.h"
#include "cora/sets/taylm/taylm.h"

#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_list(const std::vector<Taylm> &T) {
    // 1. at least one model
    if (!(!T.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("at least one model is needed"));
    }
    // 2. all over the variables of the first
    for (const Taylm &t : T) {
        if (!(t.num_vars() == T.front().num_vars())) {
            CORA_FAIL(Error::dimension_mismatch,
                      std::string("the models must range over the same variables"));
        }
    }
}

void priv_check_list(const std::vector<std::vector<Taylm>> &A) {
    // 1. a square matrix of at least one row
    for (const std::vector<Taylm> &row : A) {
        if (!(row.size() == A.size())) {
            CORA_FAIL(Error::dimension_mismatch, "the matrix must be square, a row has " +
                                                     std::to_string(row.size()) + " of " +
                                                     std::to_string(A.size()) + " models");
        }
    }
    // 2. the models of all rows, each list checked as one
    std::vector<Taylm> all;
    // 3. row after row
    for (const std::vector<Taylm> &row : A) {
        all.insert(all.end(), row.begin(), row.end());
    }
    // 4. the check of a list
    priv_check_list(all);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
