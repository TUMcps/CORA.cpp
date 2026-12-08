// priv_tensor_multiplication - the third-order tensor image of a zonotope as a zonotope
//
// Each ordered triple p of generators (g_a, g_b, g_c) contributes the vector with the entries
// sum_jkl M[i, j, k, l] g_a[j] g_b[k] g_c[l] to column map[p] of H, for all triples at once: one
// product of the generator triples and one matrix product.
//
// Syntax:
//           Zonotope R = priv_tensor_multiplication(Z, M, list);
//
// Inputs:
//           Z - zonotope centered at the origin (batches allowed)
//           M - the third-order tensor (n, n, n, n)
//           list - the triples of generators perm (P, 3), the columns of H comb (C, 3), and the
//             column each triple adds to map (P)
//           operation - the name of the operation in the message
//
// Outputs:
//           R - zonotope (0, H) with H (..., n, C)
//
// See also: tensor_multiplication, tensor_multiplication_zono

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA's loop over perm as one product, shared by tensor_multiplication and
//                tensor_multiplication_zono

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Helpers ---------------------------------------------------------------------------------------

/// The shape of the batch of `like` followed by `tail`.
Shape aux_shape(const Tensor &like, std::initializer_list<int64_t> tail) {
    Shape shape;
    for (int64_t i = 0; i + 2 < like.ndim(); ++i) {
        shape.push_back(like.shape()[i]);
    }
    for (const int64_t size : tail) {
        shape.push_back(size);
    }
    return shape;
}

/// The entries of column `k` of the triples of `perm`, as column indices of G.
std::vector<int64_t> aux_column(const std::vector<std::vector<int64_t>> &perm, std::size_t k) {
    std::vector<int64_t> out;
    out.reserve(perm.size());
    for (const auto &triple : perm) {
        out.push_back(triple[k]);
    }
    return out;
}


// Lists -----------------------------------------------------------------------------------------

/// Raises unless perm and map are consistent: map has one entry per row of perm, every row of perm
/// three generators among the m, every entry of map a column among the `columns` of H.
void aux_check_lists(const Zonotope::TensorLists &list, int64_t m, int64_t columns,
                     const char *operation) {
    // the lists: a triple of generators per row of perm, a column of H per row of map
    if (list.map.size() != list.perm.size()) {
        CORA_FAIL(Error::wrong_value, std::string(operation) + ": " +
                                          (std::string("map needs one entry per row of perm")));
    }
    for (const auto &triple : list.perm) {
        if (triple.size() != 3) {
            CORA_FAIL(Error::wrong_value,
                      std::string(operation) + ": " +
                          (std::string("every row of perm must have 3 entries, one per factor")));
        }
        for (const int64_t j : triple) {
            if (j < 0 || j >= m) {
                CORA_FAIL(Error::wrong_value, std::string(operation) + ": " +
                                                  ("perm has the generator " + std::to_string(j) +
                                                   ", outside [0, " + std::to_string(m) + ")"));
            }
        }
    }
    // every triple adds to a column of H
    for (const int64_t j : list.map) {
        if (j < 0 || j >= columns) {
            CORA_FAIL(Error::wrong_value, std::string(operation) + ": " +
                                              ("map has the column " + std::to_string(j) +
                                               ", outside [0, " + std::to_string(columns) + ")"));
        }
    }
}

/// The products g_a[j] g_b[k] g_c[l] of the three generators of every triple, as (..., n^3, P).
Tensor aux_triple_products(const Tensor &G, const Zonotope::TensorLists &list, int64_t n,
                           int64_t P) {
    const Tensor g1 = G.take(aux_column(list.perm, 0), -1).reshape(aux_shape(G, {n, 1, 1, P}));
    const Tensor g2 = G.take(aux_column(list.perm, 1), -1).reshape(aux_shape(G, {1, n, 1, P}));
    const Tensor g3 = G.take(aux_column(list.perm, 2), -1).reshape(aux_shape(G, {1, 1, n, P}));
    return g1.multiply(g2).multiply(g3).reshape(aux_shape(G, {n * n * n, P}));
}

/// The (P, C) matrix that adds column p to the column map[p] of H.
Tensor aux_selection(const Tensor &G, const Zonotope::TensorLists &list, int64_t P, int64_t C) {
    std::vector<double> selection(std::size_t(P * C), 0.0);
    for (int64_t p = 0; p < P; ++p) {
        selection[p * C + list.map[p]] = 1.0;
    }
    return Tensor::like(G, selection, {P, C});
}

} // namespace


// ===========================================  MAIN  =========================================== //


// Checks ----------------------------------------------------------------------------------------

void priv_check_tensor_multiplication(const Zonotope &Z, const Tensor &M,
                                      const Zonotope::TensorLists &list, const char *operation) {
    // 1. the dimension, the number of generators and the number of columns of H
    const int64_t n = Z.dim(), m = Z.nr_generators(), columns = list.comb.size();
    // 2. the tensor is third order, not the second-order form
    if (M.ndim() == 3) {
        CORA_FAIL(Error::not_supported,
                  std::string(operation) + ": " +
                      (std::string("the second-order form fails in CORA for every input (it "
                                   "indexes the cell M as an array)")));
    }
    // 3. the tensor is (n, n, n, n)
    if (M.shape() != Shape{n, n, n, n}) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": " +
                      ("M must be a third-order tensor (" + std::to_string(n) + ", " +
                       std::to_string(n) + ", " + std::to_string(n) + ", " + std::to_string(n) +
                       "), got the shape " + shape_text(M.shape())));
    }
    // 4. the lists are consistent
    aux_check_lists(list, m, columns, operation);
    // 5. CORA leaves H undefined for another center and fails
    if (Z.center().expand_dims(-1).detach().abs().max().item() != 0) {
        CORA_FAIL(Error::wrong_value,
                  std::string(operation) + ": " +
                      (std::string("the center of the zonotope must be the origin")));
    }
}


// The image -------------------------------------------------------------------------------------

Zonotope priv_tensor_multiplication(const Zonotope &Z, const Tensor &M,
                                    const Zonotope::TensorLists &list) {
    // 1. the generators as columns
    const Tensor &G = Z.generators().matrix_transpose();
    // 2. the dimension, the number of triples and the number of columns of H
    const int64_t n = Z.dim(), P = list.perm.size(), C = list.comb.size();
    // 3. the zero center
    const Tensor zero = Z.center().expand_dims(-1).zeros_like();
    // 4. without triples H is zero
    if (P == 0) {
        return Zonotope(zero.squeeze(-1), (G.zeros_like(aux_shape(G, {n, C}))).matrix_transpose());
    }
    // 5. the three generators of every triple, multiplied entry by entry
    const Tensor products = aux_triple_products(G, list, n, P);
    // 6. tildeH(:, p) for every triple
    const Tensor tilde = M.reshape({n, n * n * n}).matmul(products);
    // 7. the sums into the columns of H
    const Tensor selection = aux_selection(G, list, P, C);
    // 8. the zonotope (0, H)
    return Zonotope(zero.squeeze(-1), (tilde.matmul(selection)).matrix_transpose());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
