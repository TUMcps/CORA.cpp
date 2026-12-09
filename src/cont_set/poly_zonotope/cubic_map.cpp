// cubic_map - the image of a polynomial zonotope under a cubic map
//
// The map is
//
//           z_i = sum_k x_k (x' T[i][k] x)
//
// The independent generators become dependent first, each on a factor of its own, and one zero
// generator per coordinate is added (the error interval of the rounding). Then every ordered triple
// (a, b, c) of the N generators of [c, G], the center first, is a generator of the image, the first
// the slowest index, with the sum of the three exponent vectors: its entry i is sum_k a_k (b'
// T[i][k] c). The center of the image is 0 and the image has N^3 generators and no independent
// generators. The result is exact in the factors; the way CORA keeps the independent part
// independent and encloses its cubic terms differs (docs/cora-differences.md).
//
// Syntax:
//           S = pZ.cubic_map(T);
//           S = pZ.cubic_map(T, ind);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           T - one list per output i of n matrices T[i][k] (n, n), at least one output; otherwise
//             Error::wrong_value or Error::dimension_mismatch
//           ind - for every output i the indices k that enter it, in 0, ..., n - 1
//             (Error::wrong_value outside); one list per output, or empty for all k (default);
//             optional
//
// Outputs:
//           S - the image of dimension equal to the number of outputs, without independent
//             generators
//
// See also: quad_map, linear_map

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/cubMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of output i: row a, column (b, c) of Zext T[i][k] summed over k, flattened; every
/// sum nests to the right (the last term first).
Tensor aux_output(const Tensor &Zext, const std::vector<Tensor> &Ti,
                  const std::vector<int64_t> &ind) {
    const int64_t N = Zext.shape()[0], n = Zext.shape()[1];
    const Tensor Zt = Zext.matrix_transpose();
    // the forms b' T c of the columns, one row per k; a missing k is a zero row
    std::vector<Tensor> rows(std::size_t(n), Zext.zeros_like({1, N * N}));
    for (const int64_t k : ind) {
        rows[std::size_t(k)] = priv_matmul_nested(Zext, priv_matmul_nested(Ti[std::size_t(k)], Zt))
                                   .reshape({1, N * N});
    }
    const Tensor forms = Tensor::concat(rows, -2);
    return priv_matmul_nested(Zext, forms).reshape({1, N * N * N});
}


// Steps -------------------------------------------------------------------------------------------

/// The generators of every output, one row each; the default of ind is every k.
Tensor aux_outputs(const Tensor &Zext, const std::vector<std::vector<Tensor>> &T,
                   const std::vector<std::vector<int64_t>> &ind) {
    std::vector<int64_t> all;
    all.reserve(std::size_t(Zext.shape()[1]));
    for (int64_t k = 0; k < Zext.shape()[1]; ++k) {
        all.push_back(k);
    }
    std::vector<Tensor> outputs;
    outputs.reserve(T.size());
    for (std::size_t i = 0; i < T.size(); ++i) {
        outputs.push_back(aux_output(Zext, T[i], ind.empty() ? all : ind[i]));
    }
    return Tensor::concat(outputs, -2).matrix_transpose();
}

/// The exponents of the triples of columns, the first column the slowest.
Exponents aux_triple_exponents(const Exponents &Ee) {
    Exponents E;
    E.reserve(Ee.size() * Ee.size() * Ee.size());
    for (const std::vector<int> &a : Ee) {
        for (const std::vector<int> &b : Ee) {
            for (const std::vector<int> &c : Ee) {
                std::vector<int> e = a;
                for (std::size_t r = 0; r < e.size(); ++r) {
                    e[r] += b[r] + c[r];
                }
                E.push_back(std::move(e));
            }
        }
    }
    return E;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::cubic_map are wrong.
void aux_check_inputs(const std::vector<std::vector<Tensor>> &T, int64_t n,
                      const std::vector<std::vector<int64_t>> &ind) {
    if (!(!T.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("cubic_map: T needs at least one output"));
    }
    // the matrices: one per output and coordinate, each (n, n)
    for (const std::vector<Tensor> &Ti : T) {
        if (!(int64_t(Ti.size()) == n)) {
            CORA_FAIL(Error::dimension_mismatch, "cubic_map: every output needs " +
                                                     std::to_string(n) + " matrices, got " +
                                                     std::to_string(Ti.size()));
        }
        for (const Tensor &M : Ti) {
            if (!(M.ndim() == 2 && M.shape()[0] == n && M.shape()[1] == n)) {
                CORA_FAIL(Error::dimension_mismatch,
                          "cubic_map: the matrices must be (" + std::to_string(n) + ", " +
                              std::to_string(n) + "), got " + shape_text(M.shape()));
            }
        }
    }
    if (!(ind.empty() || ind.size() == T.size())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("cubic_map: ind needs one list per output"));
    }
    // a k outside the matrices is refused
    for (const std::vector<int64_t> &list : ind) {
        for (const int64_t k : list) {
            if (!(k >= 0 && k < n)) {
                CORA_FAIL(Error::wrong_value, std::string("cubic_map: ind outside the matrices"));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::cubic_map(const std::vector<std::vector<Tensor>> &T,
                                     const std::vector<std::vector<int64_t>> &ind) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(T, dim(), ind);
    }

    // 1. the exact image of the dependent set
    const PolyZonotope D = priv_absorb_rounding(*this);
    // 2. the center and the generators as rows
    const Tensor Zext = Tensor::concat({D.center().expand_dims(0), D.generators()}, -2);
    // 3. the exponents with the center's zero column
    const Exponents Ee = priv_extended_exponents(D.exponents(), D.ids().size());
    // 4. the generators of each output
    const Tensor G = aux_outputs(Zext, T, ind);
    // 5. the exponents of the triples
    Exponents E = aux_triple_exponents(Ee);
    // 6. the set
    return {Zext.zeros_like({int64_t(T.size())}),
            G,
            Zext.zeros_like({0, int64_t(T.size())}),
            std::move(E),
            D.ids(),
            detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
