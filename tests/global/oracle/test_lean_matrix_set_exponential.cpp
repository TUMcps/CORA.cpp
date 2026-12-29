// test_lean_matrix_set_exponential - two exponentials of matrix sets against the CORALean oracle
//
// Bit for bit: expm_mixed of a matrix zonotope (center and generators of the first part, the
// interval matrix of the rest, matZonotope.expmMixedSum) and expm_norm_infinity of an interval
// matrix (intervalMatrix.expmNormInf).

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@matZonotope/expmMixed.m [reals]
// ORACLE: matrixSet/@intervalMatrix/expmNormInf.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <array>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // one and two generators, the split at 2 and above, two steps
    oracle::run("matZonotope.expmMixedSum", [](oracle::Random &rnd) {
        for (const auto &[n, h] : {std::array<int64_t, 2>{1, 1}, {2, 2}, {3, 3}}) {
            const Zonotope drawn = rnd.mat_zonotope(n, n, h);
            const Zonotope A = Zonotope::matrix(drawn.center() * 0.2, drawn.generators() * 0.1);
            for (const double r : {0.3, 1.0}) {
                for (const auto &[order, max_order] :
                     {std::array<int64_t, 2>{2, 3}, {3, 6}, {4, 8}}) {
                    const auto mine = mat_exp::expm_mixed(A, r, order, max_order);
                    const auto [first, rest] =
                        lean::MatZonotope(A).expm_mixed_sum(r, order, max_order);
                    const std::string what =
                        "expmMixed n=" + std::to_string(n) + " order=" + std::to_string(order);
                    oracle::check(what, mine.enclosure, first);
                    oracle::check(mine.enclosure_rest, rest);
                }
            }
        }
    });
    // the closed-form bound of the norm, at times where it is defined
    oracle::run("intervalMatrix.expmNormInf", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3, 4}) {
            const Tensor C = rnd.matrix(n, n) * 0.3, S = rnd.matrix(n, n).abs() * 0.05;
            const Interval A(C - S, C + S);
            for (const double t : {0.0, 0.05, 0.2}) {
                const double mine = mat_exp::expm_norm_infinity(A, t).item();
                const double theirs = lean::IntervalMatrix(A).expm_norm_infinity(t);
                oracle::check("expmNormInf n=" + std::to_string(n), Tensor({mine}),
                              Tensor({theirs}));
            }
        }
    });
    return test::finish("lean matrix set exponential");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
