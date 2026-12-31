// priv_linear_terms - the terms beside A of a linear system, which both of its classes share
//
//           A x + B u + c + E w,   y = C x + D u + k + F v
//
// The number of outputs is that of the rows of C, or of the states without C; the number of inputs
// is that of the columns of B and of D, which must agree.
//
// Syntax:
//           v = priv_offset(v);
//           priv_check_linear_terms(n, terms);
//           S = priv_state_matrix(A, terms);
//           parts = priv_split_state_matrix(S, terms);
//           bool zero = priv_zero_term(M);
//
// Inputs:
//           v - an offset, (n) or (n, 1); none: zero
//           n - the number of states
//           A - the state matrix (n, n)
//           terms - the matrices and offsets of the system
//           M - one of them
//
// Outputs:
//           v - the offset (n)
//           S - the matrix [A B c E]
//           parts - its parts
//           zero - whether the term is absent or zero
//
// See also: priv_linear_terms.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/linearSys.m
// CORA: contDynamics/@linearSysDT/linearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless a matrix has `size` entries along the axis; `needs` says what it must be.
void aux_check_matrix(const std::optional<Tensor> &M, int64_t axis, int64_t size,
                      const std::string &needs) {
    if (M && !(M->ndim() == 2 && M->shape()[axis] == size)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  needs + ", got the shape " + shape_text(M->shape()));
    }
}

/// Raises unless an offset is a vector of `size` entries.
void aux_check_offset(const std::optional<Tensor> &v, int64_t size, const std::string &needs) {
    if (v && !(v->ndim() == 1 && v->shape()[0] == size)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  needs + ", got the shape " + shape_text(v->shape()));
    }
}

/// Raises unless B, c, E and the columns of C fit the n states.
void aux_check_state(int64_t n, const LinearTerms &terms) {
    const std::string rows = " with the n = " + std::to_string(n) + " rows of A";
    aux_check_matrix(terms.B, 0, n, "B must be a matrix (n, m)" + rows);
    aux_check_offset(terms.c, n, "the offset c must be a vector (n)" + rows);
    aux_check_matrix(terms.E, 0, n, "E must be a matrix (n, r)" + rows);
    // a vector may be meant as c
    aux_check_matrix(terms.C, 1, n,
                     "C must be a matrix (p, n) with the n = " + std::to_string(n) +
                         " columns of A (an offset c is an argument of its own)");
}

/// Raises unless D, k and F fit the p outputs, and D the inputs of B.
void aux_check_output(int64_t p, const LinearTerms &terms) {
    const std::string outputs = " with the p = " + std::to_string(p) + " rows of C";
    aux_check_matrix(terms.D, 0, p, "D must be a matrix (p, m)" + outputs);
    aux_check_offset(terms.k, p, "the offset k must be a vector (p)" + outputs);
    aux_check_matrix(terms.F, 0, p, "F must be a matrix (p, s)" + outputs);
    if (terms.B) {
        const int64_t m = terms.B->shape()[1];
        aux_check_matrix(terms.D, 1, m,
                         "D must have the m = " + std::to_string(m) + " columns of B");
    }
}


// Columns -----------------------------------------------------------------------------------------

/// The number of columns of a term of the state: 1 for an offset, 0 for none.
int64_t aux_columns(const std::optional<Tensor> &M) {
    return !M ? 0 : (M->ndim() == 2 ? M->shape()[1] : 1);
}

/// The columns of S from `at` on, as many as the term has; none without it.
std::optional<Tensor> aux_take(const Tensor &S, int64_t at, const std::optional<Tensor> &M) {
    return M ? std::optional(S.slice(1, at, at + aux_columns(M))) : std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Tensor> priv_offset(std::optional<Tensor> v) {
    // 1. a vector stays
    if (!v || v->ndim() != 2 || v->shape()[1] != 1) {
        return v;
    }
    // 2. a column becomes one
    return v->reshape(Shape{v->shape()[0]});
}

void priv_check_linear_terms(int64_t n, const LinearTerms &terms) {
    // 1. the terms of the state against the rows of A
    aux_check_state(n, terms);
    // 2. those of the output against the rows of C
    aux_check_output(terms.C ? terms.C->shape()[0] : n, terms);
}

Tensor priv_state_matrix(const Tensor &A, const LinearTerms &terms) {
    // 1. A first
    std::vector<Tensor> columns{A};
    // 2. the terms that are there, the offset as a column
    for (const std::optional<Tensor> &M : {terms.B, terms.c, terms.E}) {
        if (M) {
            columns.push_back(M->ndim() == 1 ? M->expand_dims(-1) : *M);
        }
    }
    // 3. the matrix
    return Tensor::concat(columns, 1);
}

StateTerms priv_split_state_matrix(const Tensor &S, const LinearTerms &terms) {
    // 1. where the columns of each term begin
    const int64_t n = S.shape()[0], at_c = n + aux_columns(terms.B),
                  at_E = at_c + aux_columns(terms.c);
    // 2. A, B, c and E in this order
    return {S.slice(1, 0, n), aux_take(S, n, terms.B), aux_take(S, at_c, terms.c),
            aux_take(S, at_E, terms.E)};
}

bool priv_zero_term(const std::optional<Tensor> &M) {
    // 1. the sum of the absolute entries is exactly zero only if all are; that of NaN is not
    return !M || M->numel() == 0 || M->abs().sum().item() == 0.0;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
