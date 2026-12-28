// test_lean_interval_matrix_expm - the exponential of an interval matrix
//
// expm_independent, expm, expm_independent_mixed and expm_mixed at the step one, bit for bit
// against CORALean's intervalMatrix.expmSum, expmDependent, expmIndMixedSum and expmMixedSum; the
// Taylor, Horner and scaling and squaring series against expmSeries.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@intervalMatrix/expm.m
// ORACLE: matrixSet/@intervalMatrix/expmDifferentAlgorithms.m
// ORACLE: matrixSet/@intervalMatrix/expmTaylorHornerScaling.m
// ORACLE: matrixSet/@intervalMatrix/private/priv_taylorSeries.m
// ORACLE: matrixSet/@intervalMatrix/private/priv_hornerTaylorSeries.m
// ORACLE: matrixSet/@intervalMatrix/private/priv_scalingSquaringHornerTaylorSeries.m
// ORACLE: matrixSet/@intervalMatrix/private/priv_intervalMatrixRemainder.m
// ORACLE: matrixSet/@intervalMatrix/expmInd.m
// ORACLE: matrixSet/@intervalMatrix/expmIndMixed.m
// ORACLE: matrixSet/@intervalMatrix/expmMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <utility>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // small and large norms: no halvings and several
    oracle::run("intervalMatrix.expmSum", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            for (const double scale : {0.125, 1.0, 4.0}) {
                const Interval A = rnd.box_matrix(n, n) * scale;
                const lean::IntervalMatrix L{lean::Interval(A)};
                for (const int64_t order : {1, 2, 5}) {
                    oracle::check(mat_exp::expm_independent(A, order).enclosure,
                                  L.expm_sum(order));
                }
            }
        }
    });
    // the second order with its dependencies, and the split series
    oracle::run("intervalMatrix.expmDependent", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            for (const double scale : {0.125, 1.0, 4.0}) {
                const Interval A = rnd.box_matrix(n, n) * scale;
                const lean::IntervalMatrix L{lean::Interval(A)};
                for (const int64_t order : {2, 3, 6}) {
                    oracle::check(mat_exp::expm(A, order).enclosure, L.expm_dependent(order));
                }
            }
        }
    });
    for (const bool dependent : {false, true}) {
        const char *op =
            dependent ? "intervalMatrix.expmMixedSum" : "intervalMatrix.expmIndMixedSum";
        oracle::run(op, [dependent](oracle::Random &rnd) {
            for (const int64_t n : {1, 2, 4}) {
                const Interval A = rnd.box_matrix(n, n);
                const lean::IntervalMatrix L{lean::Interval(A)};
                for (const auto &[order, max_order] : {std::pair{2, 3}, {2, 6}, {4, 7}}) {
                    const mat_exp::ExpmMixedResult mine =
                        dependent ? mat_exp::expm_mixed(A, 1.0, order, max_order)
                                  : mat_exp::expm_independent_mixed(A, order, max_order);
                    // both parts of the split
                    const auto [first, rest] = L.expm_split(dependent, order, max_order);
                    oracle::check(mine.enclosure, first);
                    oracle::check(mine.enclosure_rest, rest);
                }
            }
        });
    }
    // the Taylor, Horner and scaling series with the remainder of the norm bound
    oracle::run("intervalMatrix.expmSeries", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            for (const double scale : {0.125, 1.0, 4.0}) {
                const Interval A = rnd.box_matrix(n, n) * scale;
                const lean::IntervalMatrix L{lean::Interval(A)};
                for (const int64_t order : {1, 4, 8}) {
                    for (const int64_t style : {0, 1, 2, 4}) {
                        if (style == 4 && order < 2) {
                            continue;
                        }
                        const std::optional<Interval> mine =
                            mat_exp::expm_different_algorithms(A, order, style, 3);
                        const std::optional<lean::Interval> theirs =
                            style == 4 ? std::optional<lean::Interval>(L.expm_dependent(order))
                                       : L.expm_series(order, style, 3);
                        // both refuse or both return the same box, the named style too
                        test::check(mine.has_value() == theirs.has_value(),
                                    "expmSeries: the same series converge");
                        if (mine && theirs) {
                            oracle::check(*mine, *theirs);
                        }
                        if (mine && style != 4) {
                            oracle::check(*mat_exp::expm_taylor_horner_scaling(A, order, style, 3),
                                          *theirs);
                        }
                    }
                }
            }
        }
    });
    return test::finish("lean interval matrix expm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
