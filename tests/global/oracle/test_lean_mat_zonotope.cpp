// test_lean_mat_zonotope - the operations of matrix zonotopes against the CORALean oracle (its
//
// `matZonotope.*` ops)
//
// At nearest the nominal part (the center and the generators, in their order) is the oracle's bit
// for bit.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// ORACLE: matrixSet/@matZonotope/center.m
// ORACLE: matrixSet/@matZonotope/intervalMatrix.m
// ORACLE: matrixSet/@matZonotope/mpower.m
// ORACLE: matrixSet/@matZonotope/mtimes.m
// ORACLE: matrixSet/@matZonotope/plus.m
// ORACLE: matrixSet/@matZonotope/powers.m
// ORACLE: matrixSet/@matZonotope/reduce.m
// ORACLE: matrixSet/@matZonotope/representsa.m
// ORACLE: matrixSet/@matZonotope/transpose.m
// ORACLE: matrixSet/@matZonotope/zonotope.m
// ORACLE: contSet/@contSet/representsa.m
// ORACLE: contSet/@contSet/representsa_.m
// ORACLE: contSet/@contSet/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::check;
using test::oracle::Random;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // (rows, cols, generators)
    const std::vector<std::array<int64_t, 3>> shapes{{2, 2, 1}, {3, 2, 2}, {4, 4, 3}};
    test::oracle::run("matZonotope.center", [&](Random &rnd) {
        for (const auto &[r, c, h] : shapes) {
            const Zonotope A = rnd.mat_zonotope(r, c, h);
            check(A.center(), lean::MatZonotope(A).center_value());
        }
    });
    test::oracle::run("matZonotope.intervalMatrix", [&](Random &rnd) {
        for (const auto &[r, c, h] : shapes) {
            const Zonotope A = rnd.mat_zonotope(r, c, h);
            check(A.interval(), lean::MatZonotope(A).interval_matrix());
        }
    });
    test::oracle::run("matZonotope.transpose", [&](Random &rnd) {
        for (const auto &[r, c, h] : shapes) {
            const Zonotope A = rnd.mat_zonotope(r, c, h);
            check(A.transpose(), lean::MatZonotope(A).transpose());
        }
    });
    test::oracle::run("matZonotope.plus", [&](Random &rnd) {
        // sums of matrix zonotopes
        for (const auto &[r, c, h] : shapes) {
            const Zonotope A = rnd.mat_zonotope(r, c, h), B = rnd.mat_zonotope(r, c, h + 1);
            check(A.plus(B), lean::MatZonotope(A).plus(lean::MatZonotope(B)));
        }
    });
    test::oracle::run("matZonotope.mtimes", [&](Random &rnd) {
        for (const auto &[r, c, h] : shapes) {
            const Zonotope A = rnd.mat_zonotope(r, c, h), B = rnd.mat_zonotope(c, r + 1, h + 1);
            check(A.matmul(B), lean::MatZonotope(A).matmul(lean::MatZonotope(B)));
        }
    });
    // integer powers, the zeroth included
    test::oracle::run("matZonotope.mpower", [&](Random &rnd) {
        for (const auto &[n, unused, h] : shapes) {
            const Zonotope A = rnd.mat_zonotope(n, n, std::min<int64_t>(h, 2));
            for (const int k : {0, 1, 2, 3}) {
                check(mat_exp::matrix_power(A, k), lean::MatZonotope(A).matrix_power(k));
            }
        }
    });
    // CORA.cpp lists the powers P, P A, P A^2 (orders 1 to 3); the oracle gives the one at offset k
    test::oracle::run("matZonotope.powers", [&](Random &rnd) {
        for (const int64_t n : {2, 3}) {
            const Zonotope A = rnd.mat_zonotope(n, n, 2), P = rnd.mat_zonotope(n, n, 1);
            const std::vector<Zonotope> powers = mat_exp::powers(A, 3, 1, P);
            for (int k = 0; k < 3; ++k) {
                check(powers[k], lean::MatZonotope(A).powers(lean::MatZonotope(P), k));
            }
        }
    });
    // the matrix zonotope as a vector zonotope
    test::oracle::run("matZonotope.zonotope", [&](Random &rnd) {
        for (const auto &[r, c, h] : shapes) {
            const Zonotope A = rnd.mat_zonotope(r, c, h);
            check(A.stacked(), lean::MatZonotope(A).zonotope());
        }
    });
    test::oracle::run("matZonotope.representsa", [&](Random &rnd) {
        for (const auto &[r, c, h] : shapes) {
            const Tensor zeros = Tensor::zeros({h, r, c}), C = rnd.matrix(r, c);
            const Zonotope random = rnd.mat_zonotope(r, c, h), point = Zonotope::matrix(C, zeros),
                           origin = Zonotope::matrix(C.zeros_like(), zeros);
            for (const char *type : {"point", "origin"}) {
                for (const Zonotope &A : {random, point, origin}) {
                    check(A.representsa(type, 0.0), lean::MatZonotope(A).representsa(type));
                    check(A.representsa(type), lean::MatZonotope(A).representsa(type));
                }
            }
            // without a tolerance a generator of any size counts, one whose square underflows too
            const Tensor tiny = Tensor::ones({h, r, c}) * 0x1p-600;
            const Zonotope small = Zonotope::matrix(C.zeros_like(), tiny);
            for (const char *type : {"point", "origin"}) {
                check(small.representsa(type), lean::MatZonotope(small).representsa(type));
            }
        }
    });
    // Girard's reduction of the stacked set, unstacked: CORA's reduce as it is meant to run
    test::oracle::run("matZonotope.reduce", [&](Random &rnd) {
        for (const auto &[r, c, h, order] : std::vector<std::array<int64_t, 4>>{
                 {2, 2, 9, 1}, {2, 3, 14, 2}, {3, 3, 20, 2}, {2, 2, 3, 1}}) {
            for (int trial = 0; trial < 2; ++trial) {
                const Zonotope A = rnd.mat_zonotope(r, c, h);
                check(A.reduce(int(order)), lean::MatZonotope(A).reduce(order));
            }
        }
    });
    // a matrix zonotope times a vector zonotope: the oracle's product with the n x 1 matrix
    // zonotope has the same generators, in another order
    test::oracle::run("matZonotope.mtimes", [](Random &rnd) {
        const auto rows = [](const Tensor &G, int64_t r) {
            const std::vector<double> v = G.data();
            std::vector<std::vector<double>> out;
            for (std::size_t k = 0; k < v.size(); k += std::size_t(r)) {
                out.emplace_back(v.begin() + std::ptrdiff_t(k),
                                 v.begin() + std::ptrdiff_t(k) + r);
            }
            std::sort(out.begin(), out.end());
            std::vector<double> sorted;
            for (const std::vector<double> &row : out) {
                sorted.insert(sorted.end(), row.begin(), row.end());
            }
            return Tensor::from_data(sorted, {int64_t(out.size()), r});
        };
        for (const int64_t h : {1, 3}) {
            for (const int64_t k : {1, 4}) {
                const Zonotope A = rnd.mat_zonotope(2, 3, h), Z = rnd.zonotope(3, k);
                const Zonotope B = Zonotope::matrix(Z.center().expand_dims(-1),
                                                    Z.generators().expand_dims(-1));
                const Zonotope mine = A.matmul(Z);
                const Zonotope theirs =
                    lean::MatZonotope(A).matmul(lean::MatZonotope(B)).gather().first;
                check("mtimes.c", mine.center(), theirs.center().squeeze(-1));
                check("mtimes.G", rows(mine.generators(), 2), rows(theirs.generators(), 2));
            }
        }
    });
    return test::finish("lean mat_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
