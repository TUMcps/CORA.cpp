// mrdivide - the quotient of a matrix of Taylor models by a square one
//
// A / B = A B^-1. A 1 by 1 divisor divides every entry. Else B^-1 starts as the inverse of the
// matrix c of the constant terms of B, and the columns of B - c, each of rank 1, are added one
// after the other by the formula of Miller [1]: (G + H)^-1 = G^-1 - G^-1 H G^-1 / (1 + tr(G^-1 H)).
// Error::wrong_value if the constant matrix is singular or one of the ranges of 1 + tr(G^-1 H)
// holds 0.
//
// Syntax:
//           Q = Taylm::mrdivide(A, B);
//
// Inputs:
//           A - the rows of a matrix of m columns of models
//           B - the rows of a square matrix of m rows of models over the same variables
//
// Outputs:
//           Q - the rows of the quotient, an enclosure
//
// Guarantee: outer
//
// See also: rdivide, det
//
// References:
//    [1] K. S. Miller. "On the inverse of the sum of matrices", Mathematics Magazine 54(2), 1981,
//        pp. 67-72.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/mrdivide.m
// CORA: contSet/@taylm/private/priv_minverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_check_list.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Models = std::vector<std::vector<Taylm>>;


// Products ----------------------------------------------------------------------------------------

/// The matrix product of two matrices of models.
Models aux_product(const Models &X, const Models &Y) {
    Models out;
    for (const std::vector<Taylm> &row : X) {
        std::vector<Taylm> line;
        for (std::size_t j = 0; j < Y.front().size(); ++j) {
            Taylm sum = row[0].times(Y[0][j]);
            for (std::size_t k = 1; k < Y.size(); ++k) {
                sum = sum.plus(row[k].times(Y[k][j]));
            }
            line.push_back(std::move(sum));
        }
        out.push_back(std::move(line));
    }
    return out;
}

/// The constant term of a model, 0 without one.
double aux_constant(const Taylm &T) {
    const auto found = T.get_coef().find(Taylm::Monomial(std::size_t(T.num_vars()), 0));
    return found == T.get_coef().end() ? 0.0 : found->second;
}


// Inverses ----------------------------------------------------------------------------------------

/// The models of the inverse of the matrix of the constant terms of B.
CORA_FROM_NUMBERS Models aux_constant_inverse(const Models &B) {
    const auto n = int64_t(B.size());
    std::vector<double> c, identity(std::size_t(n * n), 0.0);
    for (const std::vector<Taylm> &row : B) {
        for (const Taylm &T : row) {
            c.push_back(aux_constant(T));
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        identity[std::size_t(i * n + i)] = 1;
    }
    const Tensor C = Tensor::from_data(c, {n, n});
    const std::vector<double> inverse = C.solve(Tensor::from_data(identity, {n, n})).data();
    // as models of the orders of B
    Models out;
    for (int64_t i = 0; i < n; ++i) {
        std::vector<Taylm> row;
        for (int64_t j = 0; j < n; ++j) {
            const double v = inverse[std::size_t(i * n + j)];
            if (!std::isfinite(v)) {
                CORA_FAIL(Error::wrong_value,
                          "the matrix of the constant terms of the divisor is singular");
            }
            const Taylm &like = B[std::size_t(i)][std::size_t(j)];
            row.push_back(Taylm::constant(v, like.num_vars(), like.max_order()));
        }
        out.push_back(std::move(row));
    }
    return out;
}

/// The inverse of the square matrix of models B.
Models aux_inverse(const Models &B) {
    const std::size_t n = B.size();
    Models A = aux_constant_inverse(B);
    // the columns of B without the constants, one rank 1 term each
    for (std::size_t i = 0; i < n; ++i) {
        Models H;
        for (std::size_t r = 0; r < n; ++r) {
            std::vector<Taylm> row;
            for (std::size_t c = 0; c < n; ++c) {
                const Taylm &T = B[r][c];
                row.push_back(c == i ? T.plus(-aux_constant(T))
                                     : Taylm::constant(0.0, T.num_vars(), T.max_order()));
            }
            H.push_back(std::move(row));
        }
        const Models AH = aux_product(A, H);
        const Taylm scale = Taylm::rdivide(1.0, Taylm::trace(AH).plus(1.0));
        const Models AHA = aux_product(AH, A);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                A[r][c] = A[r][c].minus(scale.times(AHA[r][c]));
            }
        }
    }
    return A;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::mrdivide are wrong.
void aux_check_inputs(const Models &A, const Models &B) {
    priv_check_list(B);
    if (A.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("the dividend needs at least one row"));
    }
    for (const std::vector<Taylm> &row : A) {
        if (!(B.size() == 1 ? !row.empty() : row.size() == B.size())) {
            CORA_FAIL(Error::dimension_mismatch,
                      "every row of the dividend needs " + std::to_string(B.size()) + " models");
        }
        for (const Taylm &T : row) {
            if (T.num_vars() != B[0][0].num_vars()) {
                CORA_FAIL(Error::dimension_mismatch,
                          std::string("the models must have the same variables"));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Taylm>> Taylm::mrdivide(const std::vector<std::vector<Taylm>> &A,
                                                const std::vector<std::vector<Taylm>> &B) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, B);
    }

    // 1. a single divisor divides every entry
    if (B.size() == 1) {
        Models out = A;
        for (std::vector<Taylm> &row : out) {
            for (Taylm &T : row) {
                T = T.rdivide(B[0][0]);
            }
        }
        return out;
    }
    // 2. else the product with the inverse
    return aux_product(A, aux_inverse(B));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
