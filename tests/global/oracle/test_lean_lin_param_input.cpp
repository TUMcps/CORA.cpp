// test_lean_lin_param_input - the input solution of a linear parametric system against CORALean
//
// priv_input_solution (CORA's priv_inputSolution and priv_inputTie) and priv_tie against
// CORALean's inputSeriesOneParamFloat, for a matrix zonotope with one generator, and
// inputSeriesConstFloat, for one with several: both sides compute the powers, the remainder and the
// norm, and CORALean proves that its result encloses the true one. Whether B U + c holds the origin
// each side decides itself; in these cases they agree. Generators are dropped as exactly zero by
// CORALean and up to the machine epsilon by CORA.cpp; the sets here have none that small. Every
// operation is compared bit for bit at nearest.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       17-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linParamSys/private/priv_inputSolution.m
// ORACLE: contDynamics/@linParamSys/private/priv_inputTie.m
// ORACLE: contDynamics/@linParamSys/private/priv_tie.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/oracle/lin_param_input.h"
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

/// The series of a matrix zonotope with one generator at constant parameters, computed by both.
void aux_agree_one_param(const std::string &name, Random &rnd, int64_t n, int64_t m, bool centered,
                         bool with_B) {
    const double r = 0.1;
    const int eta = 5, order = 2;
    const Zonotope A =
        Zonotope::matrix(rnd.matrix(n, n) * 0.5, (rnd.matrix(n, n) * 0.25).expand_dims(0));
    const test::oracle::Inputs in = test::oracle::lin_param_inputs(rnd, n, m, centered, with_B);
    const LinParamSys sys(A, in.B, in.c);
    const LinParamSeries series = priv_mapping_matrix(sys, r, eta, 2);
    const lean::LinParamInputAnswer theirs =
        lean::lin_param_input({{in.B, in.c, in.U, in.u_trans, r, order}, A, eta});
    test::oracle::check_lin_param_input(name, sys, series, in, r, eta, order, theirs);
    test::check(in.holds == centered, name + ": the inputs hold the origin as set up");
}

/// The series of a matrix zonotope with gens generators at constant parameters.
void aux_agree_const(const std::string &name, Random &rnd, int64_t n, int64_t m, int64_t gens,
                     bool centered, bool with_B) {
    const double r = 0.1;
    const int eta = 5, order = 2;
    const Zonotope A = rnd.mat_zonotope(n, n, gens) * 0.3;
    const test::oracle::Inputs in = test::oracle::lin_param_inputs(rnd, n, m, centered, with_B);
    const LinParamSys sys(A, in.B, in.c);
    for (const int k : {2, 3}) {
        const LinParamSeries series = priv_mapping_matrix(sys, r, eta, k);
        const lean::LinParamInputAnswer theirs =
            lean::lin_param_input_const({{in.B, in.c, in.U, in.u_trans, r, order}, A, eta, k});
        test::oracle::check_lin_param_input(name + ", generators=" + std::to_string(gens) +
                                                ", k=" + std::to_string(k),
                                            sys, series, in, r, eta, order, theirs);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linParamSys.inputSeries", [](Random &rnd) {
        for (const auto &[n, m] : {std::pair<int64_t, int64_t>{2, 2}, {3, 2}, {3, 3}}) {
            const std::string size = ", n=" + std::to_string(n) + ", m=" + std::to_string(m);
            aux_agree_one_param("off the origin" + size, rnd, n, m, false, true);
            aux_agree_one_param("origin" + size, rnd, n, m, true, true);
            aux_agree_one_param("without B" + size, rnd, n, m, false, false);
        }
    });
    test::oracle::run("linParamSys.inputSeriesConst", [](Random &rnd) {
        for (const int64_t gens : {2, 3}) {
            aux_agree_const("several, off the origin", rnd, 3, 2, gens, false, true);
            aux_agree_const("several, origin", rnd, 2, 2, gens, true, true);
            aux_agree_const("several, without B", rnd, 2, 2, gens, false, false);
        }
    });
    return test::finish("lean lin param input");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
