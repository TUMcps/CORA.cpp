// test_lean_lin_param_input_varying - time-varying parameters against CORALean
//
// priv_mapping_matrix (CORA's expmIndMixed), priv_input_solution and priv_tie against CORALean's
// inputSeriesVaryingFloat, which CORALean proves to enclose the true result. Matrix zonotopes of
// one and two generators, with intermediate orders below and at the Taylor order. Every operation
// is compared bit for bit at nearest.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linParamSys/private/priv_inputSolution.m
// ORACLE: contDynamics/@linParamSys/private/priv_inputTie.m
// ORACLE: contDynamics/@linParamSys/private/priv_mappingMatrix.m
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

/// The mixed series of a matrix zonotope with gens generators, computed by both.
void aux_agree_varying(const std::string &name, Random &rnd, int64_t n, int64_t m, bool centered,
                       bool with_B) {
    const double r = 0.1;
    const int eta = 5, order = 2;
    for (const auto &[gens, k] : {std::pair<int64_t, int>{1, 2}, {2, 3}, {2, 5}}) {
        const std::string at =
            name + ", generators=" + std::to_string(gens) + ", k=" + std::to_string(k);
        const Zonotope G = rnd.mat_zonotope(n, n, gens);
        const Zonotope A = G * 0.3;
        const test::oracle::Inputs in = test::oracle::lin_param_inputs(rnd, n, m, centered, with_B);
        const LinParamSys sys(A, in.B, in.c, ParamType::varying);
        // the mixed series of CORA.cpp
        const LinParamSeries series = priv_mapping_matrix(sys, r, eta, k);
        // both sides start from the same inputs, step and order
        const lean::LinParamInputAnswer theirs =
            lean::lin_param_input_varying({{in.B, in.c, in.U, in.u_trans, r, order}, A, eta, k});
        test::oracle::check_lin_param_input(at, sys, series, in, r, eta, order, theirs);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linParamSys.inputSeriesVarying", [](Random &rnd) {
        for (const auto &[n, m] : {std::pair<int64_t, int64_t>{2, 2}, {3, 2}, {3, 3}}) {
            const std::string size = ", n=" + std::to_string(n) + ", m=" + std::to_string(m);
            aux_agree_varying("off the origin" + size, rnd, n, m, false, true);
            aux_agree_varying("origin" + size, rnd, n, m, true, true);
            aux_agree_varying("without B" + size, rnd, n, m, false, false);
        }
    });
    return test::finish("lean lin param input varying");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
