// test_lean_lin_param_error_solution - the input error of one step of a linear parametric system
//
// LinParamSys::error_solution against CORALean's LinParamSys.inputSeriesFloat
// (linParamSys.inputSeries), the series computed from A: with B = I, no offset and no constant
// input, the input set of the reply before its reduction is the error solution. Bit for bit at
// nearest on the lean backend, for one and for several constant parameters and for a parameter that
// changes.

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linParamSys/errorSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/oracle/lin_param_input.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One system C + b G with a constant parameter b, and an input set V.
void aux_case(Random &rnd, int64_t n, int eta) {
    const double r = 0.1;
    const Zonotope A =
        Zonotope::matrix(rnd.matrix(n, n) * 0.5, (rnd.matrix(n, n) * 0.25).expand_dims(0));
    const Zonotope V(rnd.point(n), rnd.matrix(n, 3).matrix_transpose());
    const LinParamSys sys(A);
    const Zonotope mine =
        sys.error_solution(V, alg::LinParamStandard{.time_step = r, .taylor_terms = eta});
    // an order that reduces nothing
    const lean::LinParamInputAnswer theirs = lean::lin_param_input(
        {{Tensor::eye(n), Tensor::zeros({n}), V, Tensor::zeros({n}), r, 1000}, A, eta});
    test::oracle::check("errorSolution, n = " + std::to_string(n), mine, theirs.input);
}

/// Several constant parameters: the mixed series with the products of the parameters in its square.
void aux_const(Random &rnd, int64_t n, int64_t gens) {
    const double r = 0.1;
    const Zonotope A = rnd.mat_zonotope(n, n, gens) * 0.3;
    const Zonotope V(rnd.point(n), rnd.matrix(n, 3).matrix_transpose());
    const Zonotope mine = LinParamSys(A).error_solution(
        V, alg::LinParamStandard{.time_step = r, .taylor_terms = 5, .intermediate_terms = 2});
    const lean::LinParamInputAnswer theirs = lean::lin_param_input_const(
        {{Tensor::eye(n), Tensor::zeros({n}), V, Tensor::zeros({n}), r, 1000}, A, 5, 2});
    test::oracle::check("errorSolution, generators = " + std::to_string(gens), mine, theirs.input);
}

/// Two parameters that change arbitrarily: the mixed series of independent powers.
void aux_varying(Random &rnd, int64_t n) {
    const double r = 0.1;
    const Zonotope A =
        Zonotope::matrix(rnd.matrix(n, n) * 0.5, (rnd.matrix(n, n) * 0.25).expand_dims(0));
    const Zonotope V(rnd.point(n), rnd.matrix(n, 3).matrix_transpose());
    const LinParamSys sys(A, std::nullopt, std::nullopt, ParamType::varying);
    const Zonotope mine = sys.error_solution(
        V, alg::LinParamStandard{.time_step = r, .taylor_terms = 5, .intermediate_terms = 2});
    const lean::LinParamInputAnswer theirs = lean::lin_param_input_varying(
        {{Tensor::eye(n), Tensor::zeros({n}), V, Tensor::zeros({n}), r, 1000}, A, 5, 2});
    test::oracle::check("errorSolution, varying, n = " + std::to_string(n), mine, theirs.input);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (test::oracle::available()) {
        test::oracle::run("linParamSys.inputSeries", [](Random &rnd) {
            for (const int64_t n : {1, 2, 3}) {
                aux_case(rnd, n, 4);
                aux_case(rnd, n, 6);
                aux_const(rnd, n, n + 1);
                aux_varying(rnd, n);
            }
        });
    }
    return test::finish("test_lean_lin_param_error_solution");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
