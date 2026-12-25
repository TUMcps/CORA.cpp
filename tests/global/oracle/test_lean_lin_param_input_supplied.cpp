// test_lean_lin_param_input_supplied - the input solution of a supplied series against CORALean
//
// priv_input_solution and priv_tie against CORALean's inputSeriesFloat and tieFloat on a synthetic
// series with matrix-zonotope and interval powers, supplied to both (nearest only). Every operation
// is compared bit for bit.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linParamSys/private/priv_inputSolution.m
// ORACLE: contDynamics/@linParamSys/private/priv_tie.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/oracle/lin_param_input.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "lin_param_input_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <utility>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A synthetic series, two matrix-zonotope powers and two interval powers, supplied to both.
void aux_agree_supplied(const std::string &name, Random &rnd, int64_t n, int64_t m, bool centered,
                        bool with_B) {
    const double r = 0.1;
    const int eta = 4, order = 2;
    const Zonotope A =
        Zonotope::matrix(rnd.matrix(n, n) * 0.5, (rnd.matrix(n, n) * 0.25).expand_dims(0));
    const test::oracle::Inputs in = test::oracle::lin_param_inputs(rnd, n, m, centered, with_B);
    const LinParamSys sys(A, in.B, in.c);
    // the powers and the remainder are random, no series of A
    LinParamSeries series{
        rnd.mat_zonotope(n, n, 1),
        Interval::matrix(Tensor::zeros({n, n}), Tensor::zeros({n, n})),
        {},
        {},
        Interval::matrix(rnd.matrix(n, n).abs() * -0.001, rnd.matrix(n, n).abs() * 0.001)};
    for (int i = 0; i < 2; ++i) {
        series.zono_powers.push_back(0.1 * rnd.mat_zonotope(n, n, 1));
        const Tensor lo = rnd.matrix(n, n).abs() * -0.05, hi = rnd.matrix(n, n).abs() * 0.05;
        series.int_powers.push_back(Interval::matrix(lo, hi));
    }
    // the same series for both sides
    const lean::LinParamSuppliedProblem problem{{in.B, in.c, in.U, in.u_trans, r, order},
                                                series.zono_powers,
                                                series.int_powers,
                                                series.remainder,
                                                sys.A().interval().norm(Tensor::Norm::inf).item()};
    test::oracle::check_lin_param_input(name, sys, series, in, r, eta, order,
                                        lean::lin_param_input_supplied(problem));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linParamSys.inputSeriesSupplied", [](Random &rnd) {
        for (const auto &[n, m] : {std::pair<int64_t, int64_t>{2, 2}, {3, 2}, {3, 3}}) {
            const std::string size = ", n=" + std::to_string(n) + ", m=" + std::to_string(m);
            aux_agree_supplied("off the origin" + size, rnd, n, m, false, true);
            aux_agree_supplied("origin" + size, rnd, n, m, true, true);
            aux_agree_supplied("without B" + size, rnd, n, m, false, false);
        }
    });
    return test::finish("lean lin param input supplied");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
