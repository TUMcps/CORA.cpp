// priv_opt_bernstein - the bounds of a Taylor model by the Bernstein form of its polynomial part
//
// The polynomial part, of degree at most n in each of its k variables (n the largest exponent), is
// written in the tensor Bernstein basis of degree n on [-1, 1]^k; its range lies between the
// smallest and the largest Bernstein coefficient. The coefficients come from those of the
// monomials by one linear map per variable, M = U W: W substitutes a = 2u - 1 (W(j, l) = C(l, j)
// 2^j (-1)^(l-j)), U turns the powers of u on [0, 1] into the Bernstein coefficients (U(i, j) =
// C(i, j) / C(n, j) for j <= i). The remainder is added at the end. The tensor has (n + 1)^k
// entries; more than 2^24 raise Error::out_of_memory.
//
// Syntax:
//           b = priv_opt_bernstein(T);
//
// Inputs:
//           T - a Taylor model with finite coefficients and remainder
//
// Outputs:
//           b - the bounds [lo, hi] of T
//
// Guarantee: outer
//
// See also: interval, priv_opt_bnb

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/optBernstein.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_opt.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most entries of the tensor of Bernstein coefficients.
constexpr std::size_t kMaxEntries = std::size_t(1) << 24;

/// The binomial coefficients C(i, j), 0 <= j <= i <= n, row by row of n + 1 entries.
std::vector<double> aux_binomials(std::size_t n) {
    std::vector<double> C((n + 1) * (n + 1), 0.0);
    for (std::size_t i = 0; i <= n; ++i) {
        C[i * (n + 1)] = 1.0;
        for (std::size_t j = 1; j <= i; ++j) {
            C[i * (n + 1) + j] = C[(i - 1) * (n + 1) + j - 1] + C[(i - 1) * (n + 1) + j];
        }
    }
    return C;
}

/// The map M = U W from the coefficients of the powers of a on [-1, 1] to the Bernstein
/// coefficients of degree n, row by row.
std::vector<double> aux_map(std::size_t n) {
    const std::vector<double> C = aux_binomials(n);
    const std::size_t w = n + 1;
    std::vector<double> W(w * w, 0.0), M(w * w, 0.0);
    // W(j, l): the coefficient of u^j in (2u - 1)^l
    for (std::size_t l = 0; l <= n; ++l) {
        for (std::size_t j = 0; j <= l; ++j) {
            const double sign = (l - j) % 2 == 0 ? 1.0 : -1.0;
            W[j * w + l] = C[l * w + j] * double(std::size_t(1) << j) * sign;
        }
    }
    // M = U W with U(i, j) = C(i, j) / C(n, j) for j <= i, summed from the last j on
    for (std::size_t i = 0; i <= n; ++i) {
        for (std::size_t j = i + 1; j-- > 0;) {
            for (std::size_t l = 0; l <= n; ++l) {
                M[i * w + l] += C[i * w + j] / C[n * w + j] * W[j * w + l];
            }
        }
    }
    return M;
}

/// The tensor A with the map M applied along axis `axis` (stride (n + 1)^axis).
std::vector<double> aux_apply(const std::vector<double> &A, const std::vector<double> &M,
                              std::size_t n, std::size_t stride) {
    std::vector<double> out(A.size(), 0.0);
    const std::size_t w = n + 1;
    for (std::size_t base = 0; base < A.size(); ++base) {
        // the entries of the fibre through `base` with index 0 on this axis
        if ((base / stride) % w != 0) {
            continue;
        }
        for (std::size_t i = 0; i <= n; ++i) {
            for (std::size_t l = 0; l <= n; ++l) {
                out[base + i * stride] += M[i * w + l] * A[base + l * stride];
            }
        }
    }
    return out;
}

/// The coefficients of the monomials of T in a tensor of (n + 1)^k entries.
std::vector<double> aux_coefficients(const Taylm &T, std::size_t n, std::size_t size) {
    std::vector<double> A(size, 0.0);
    for (const auto &[m, c] : T.get_coef()) {
        std::size_t index = 0, stride = 1;
        for (const int e : m) {
            index += std::size_t(e) * stride;
            stride *= n + 1;
        }
        A[index] += c;
    }
    return A;
}

/// The largest exponent n of T and the number (n + 1)^k of entries of its tensor.
std::array<std::size_t, 2> aux_size(const Taylm &T) {
    std::size_t n = 0, size = 1;
    for (const auto &[m, c] : T.get_coef()) {
        for (const int e : m) {
            n = std::max(n, std::size_t(e));
        }
    }
    for (int64_t i = 0; i < T.num_vars() && size <= kMaxEntries; ++i) {
        size *= n + 1;
    }
    if (size > kMaxEntries) {
        CORA_FAIL(Error::out_of_memory, "the Bernstein form of degree " + std::to_string(n) +
                                            " in " + std::to_string(T.num_vars()) +
                                            " variables has more than 2^24 coefficients");
    }
    return {n, size};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::array<double, 2> priv_opt_bernstein(const Taylm &T) {
    // 1. the degree per variable and the coefficients of the monomials in a tensor
    const auto [n, size] = aux_size(T);
    std::vector<double> A = aux_coefficients(T, n, size);
    // 2. the map of one variable
    const std::vector<double> M = aux_map(n);
    // 3. the map applied along every axis
    for (std::size_t axis = 0, stride = 1; axis < std::size_t(T.num_vars());
         ++axis, stride *= n + 1) {
        A = aux_apply(A, M, n, stride);
    }
    // 4. the range of the Bernstein coefficients plus the remainder
    const auto [lo, hi] = std::minmax_element(A.begin(), A.end());
    return {*lo + T.remainder()[0], *hi + T.remainder()[1]};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
