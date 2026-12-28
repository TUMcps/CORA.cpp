// test_lean_mat_polytope_products - products, powers and the vector forms of matrix polytopes
//
// Bit for bit against the matPolytope.* operations of the oracle, the vertices in their order: the
// products of two matrix polytopes of random shapes and vertex counts and with one matrix from the
// left and the right (a polytope of one vertex), the powers 0 to 3, the polytope of the stacked
// columns and a polytope of vectors as one of columns. Factors that are 1 x 1 numbers scale a
// matrix polytope here; CORALean defines the product of fitting matrices only.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@matPolytope/mtimes.m
// ORACLE: matrixSet/@matPolytope/mpower.m
// ORACLE: matrixSet/@matPolytope/polytope.m
// ORACLE: contSet/@polytope/matPolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/json.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random matrix polytope of k vertices (r, c).
Polytope aux_random(oracle::Random &rnd, int64_t k, int64_t r, int64_t c) {
    std::vector<Tensor> vertices;
    vertices.reserve(std::size_t(k));
    for (int64_t i = 0; i < k; ++i) {
        vertices.push_back(rnd.matrix(r, c));
    }
    return Polytope::matrix(Tensor::stack(vertices));
}

/// The matrix polytope as the operand `key`.
lean::Operand aux_operand(const char *key, const Polytope &A) {
    const Tensor W = A.vertex_matrices();
    std::vector<lean::Tensor> vertices;
    vertices.reserve(std::size_t(W.size(0)));
    for (int64_t i = 0; i < W.size(0); ++i) {
        vertices.emplace_back(W.slice(0, i, i + 1).squeeze(0));
    }
    const lean::Wire V(vertices);
    return {key, lean::Wire(Json::object().set("V", V.json), V.dtype)};
}

/// The vertex matrices of A against the oracle's `mP`, one by one in their order.
void aux_check(const std::string &what, const Polytope &A, const lean::Reply &r) {
    const Tensor W = A.vertex_matrices();
    const auto theirs = r.member("mP").get<std::vector<lean::Tensor>>("V");
    test::check(W.size(0) == int64_t(theirs.size()), what + ": as many vertices");
    for (int64_t i = 0; i < W.size(0) && i < int64_t(theirs.size()); ++i) {
        oracle::check(what, W.slice(0, i, i + 1).squeeze(0), theirs[std::size_t(i)]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("matPolytope.mtimes", [](oracle::Random &rnd) {
        const auto agree = [](const std::string &what, const Polytope &mine, const Polytope &A,
                              const Polytope &B) {
            aux_check(
                what, mine,
                lean::ask("matPolytope.mtimes", {aux_operand("mP", A), aux_operand("mP2", B)}));
        };
        const Polytope A = aux_random(rnd, 3, 2, 3), B = aux_random(rnd, 4, 3, 2);
        const Polytope C = aux_random(rnd, 1, 4, 1), D = aux_random(rnd, 2, 1, 5);
        agree("A B", A.matmul(B), A, B);
        agree("B A", B.matmul(A), B, A);
        agree("column times row", C.matmul(D), C, D);
        // a matrix from either side
        const Tensor M = rnd.matrix(4, 2), N = rnd.matrix(3, 3);
        agree("M A", A.linear_map(M), Polytope::matrix(Tensor::stack({M})), A);
        agree("A N", A.matmul_right(N), A, Polytope::matrix(Tensor::stack({N})));
    });
    oracle::run("matPolytope.mpower", [](oracle::Random &rnd) {
        // not n = 1: CORA.cpp keeps a set of numbers as its two ends, the oracle every product
        for (const int64_t n : {2, 3}) {
            const Polytope A = aux_random(rnd, 2, n, n);
            for (int64_t k = 0; k <= 3; ++k) {
                aux_check("A^" + std::to_string(k), cora::dynamics::mat_exp::matrix_power(A, k),
                          lean::ask("matPolytope.mpower", {aux_operand("mP", A), {"exponent", k}}));
            }
        }
    });
    oracle::run("matPolytope.polytope", [](oracle::Random &rnd) {
        for (const auto &[k, r, c] : {std::array<int64_t, 3>{3, 2, 3}, {1, 3, 1}, {4, 1, 2}}) {
            const Polytope A = aux_random(rnd, k, r, c);
            oracle::check(
                A.stacked(),
                lean::ask("matPolytope.polytope", {aux_operand("mP", A)}).get<lean::Polytope>("P"));
        }
    });
    oracle::run("matPolytope.ofPolytope", [](oracle::Random &rnd) {
        for (const auto &[k, n] : {std::array<int64_t, 2>{5, 3}, {1, 2}, {2, 1}}) {
            const Polytope P(rnd.matrix(k, n));
            aux_check("columns", P.mat_polytope(),
                      lean::ask("matPolytope.ofPolytope", {{"P", lean::Polytope(P)}}));
        }
    });
    return test::finish("lean matrix polytope products");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
