// test_lean_zonotope_tensor_multiplication - tensor_multiplication and its tensor-zonotope form of
//
// Zonotope against the CORALean oracle
//
// The zonotope is centered at the origin, as CORA requires; the lists are CORA's options.list for
// m generators (the ordered triples, the sorted ones and the column of each). The oracle's M is the
// third-order tensor as n blocks of n matrices (n, n): M[i][j] is M(i, j, :, :) of CORA.cpp. The
// center and every generator are compared bit for bit on the lean backend, whose matrix products
// sum in CORALean's order; the other backends agree within their tolerance.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/tensorMultiplication.m
// ORACLE: contSet/@zonotope/tensorMultiplication_zono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "../../sets/zonotope/tensor_lists.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A tensor (n, n, n, n) of random numbers, and the same as the oracle's n blocks of n matrices.
struct Tensor4 {
    Tensor tensor;
    lean::Zonotope::Tensor3 blocks;
};

Tensor4 aux_tensor(oracle::Random &rnd, int n) {
    std::vector<double> data(n * n * n * n);
    for (double &x : data) {
        x = rnd.scalar();
    }
    Tensor4 result{Tensor::from_data(data, {n, n, n, n}), lean::Zonotope::Tensor3(n)};
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const auto first = data.begin() + (i * n + j) * n * n;
            result.blocks[i].push_back(
                lean::Tensor::from(Tensor::from_data({first, first + n * n}, {n, n})));
        }
    }
    return result;
}

/// The oracle's lists for CORA's: the ordered triples, the column of each, and the column count.
lean::Zonotope::TensorLists aux_lists(const Zonotope::TensorLists &list) {
    lean::Zonotope::TensorLists result;
    for (const auto &triple : list.perm) {
        result.perm.push_back(triple);
    }
    result.map = list.map;
    result.C = static_cast<int64_t>(list.comb.size());
    return result;
}

/// A zonotope of n dimensions and m generators centered at the origin.
Zonotope aux_origin_centered(oracle::Random &rnd, int n, int m) {
    return {Tensor::zeros({n}), rnd.matrix(n, m).matrix_transpose()};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.tensorMultiplication", [](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{1, 2}, {2, 2}, {3, 3}}) {
            const Zonotope Z = aux_origin_centered(rnd, n, m);
            const Tensor4 M = aux_tensor(rnd, n);
            const Zonotope::TensorLists list = test::triples(m);
            oracle::check(Z.tensor_multiplication(M.tensor, list),
                          lean::Zonotope(Z).tensor_multiplication(M.blocks, aux_lists(list)));
        }
    });
    oracle::run("zonotope.tensorMultiplication_zono", [](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{1, 2}, {2, 2}, {3, 3}}) {
            const Zonotope Z = aux_origin_centered(rnd, n, m);
            const Tensor4 center = aux_tensor(rnd, n), first = aux_tensor(rnd, n),
                          second = aux_tensor(rnd, n);
            const Zonotope::TensorLists list = test::triples(m);
            // the tensor multiplication
            oracle::check(
                Z.tensor_multiplication_zono(center.tensor, {first.tensor, second.tensor}, list),
                lean::Zonotope(Z).tensor_multiplication_zono(
                    center.blocks, {first.blocks, second.blocks}, aux_lists(list)));
        }
    });
    return test::finish("lean zonotope tensor_multiplication");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
