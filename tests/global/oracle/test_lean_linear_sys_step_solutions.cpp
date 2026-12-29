// test_lean_linear_sys_step_solutions - the solutions of one step of x' = Ax against CORALean
//
// homogeneous_solution, particular_solution_time_varying, particular_solution_constant and
// affine_solution against linearSys.stepSolutions, bit for bit at nearest, on random systems of
// one to four states and on a singular one. e^{A dt} and, where CORA.cpp takes the closed form, the
// integral A^-1 (e^{A dt} - I) are CORA.cpp's, operands of the oracle's definitions. Columns of
// zeros are left out on both sides: only their number differs.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_curvatureState.m
// ORACLE: contDynamics/@linearSys/private/priv_curvatureInput.m
// ORACLE: contDynamics/@linearSys/homogeneousSolution.m
// ORACLE: contDynamics/@linearSys/particularSolution_timeVarying.m
// ORACLE: contDynamics/@linearSys/particularSolution_constant.m
// ORACLE: contDynamics/@linearSys/affineSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center and the generators of a zonotope, generator by generator, those of zeros left out.
std::vector<double> aux_nonzero(const Zonotope &Z) {
    std::vector<double> out = Z.center().data();
    const Tensor &G = Z.generators();
    const std::vector<double> data = G.data();
    const std::size_t n = out.size();
    for (std::size_t j = 0; n > 0 && j + n <= data.size(); j += n) {
        bool zero = true;
        for (std::size_t i = 0; i < n; ++i) {
            zero = zero && data[j + i] == 0.0;
        }
        if (!zero) {
            out.insert(out.end(), data.begin() + std::ptrdiff_t(j),
                       data.begin() + std::ptrdiff_t(j + n));
        }
    }
    return out;
}

/// CORA.cpp's set against the oracle's.
void aux_check(const std::string &what, const Zonotope &mine, const lean::Zonotope &theirs) {
    const std::vector<double> a = aux_nonzero(mine), b = aux_nonzero(theirs.gather().first);
    test::check(a.size() == b.size(), what + ": as many generators that are not zero");
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        oracle::check(what + " entry " + std::to_string(i), a[i], b[i]);
    }
}

/// The four solutions of the system A for a random start set and input.
void aux_compare(oracle::Random &rnd, const Tensor &A, const Zonotope &U, const std::string &at) {
    const int64_t n = A.shape()[0];
    const LinearSys sys(A);
    const Zonotope X = rnd.zonotope(n, 3);
    const Tensor u = rnd.point(n);
    const double dt = rnd.uniform(0.01, 0.3);
    const int terms = 4;

    // CORA.cpp's exponential and, where it takes it, its integral
    TaylorLinSys taylor(A);
    const Tensor e_at = taylor.e_adt(dt);
    const std::optional<Tensor> integral = taylor.closed_integral(dt);
    const auto ask = [&](const Zonotope &P) {
        std::vector<lean::Operand> fields{{"A", lean::Tensor(A)},       {"X", lean::Zonotope(X)},
                                          {"V", lean::Zonotope(U)},     {"P", lean::Zonotope(P)},
                                          {"eAdt", lean::Tensor(e_at)}, {"timeStep", dt},
                                          {"taylorTerms", terms}};
        if (integral) {
            fields.push_back({"integral", lean::Tensor(*integral)});
        }
        return lean::ask("linearSys.stepSolutions", fields);
    };
    // the set P of the constant input, then the point u of affine_solution
    const lean::Reply S = ask(U), Su = ask(Zonotope(u, u.zeros_like({0, n})));

    // 1. the homogeneous solution
    const HomogeneousSolution H = sys.homogeneous_solution(X, dt, terms);
    const lean::Reply h = S.member("homogeneous");
    aux_check("homogeneous time point" + at, H.time_point, h.get<lean::Zonotope>("timePoint"));
    aux_check("homogeneous interval" + at, H.time_interval, h.get<lean::Zonotope>("timeInterval"));
    aux_check("homogeneous curvature" + at, H.state_curvature, h.get<lean::Zonotope>("curvature"));
    // 2. the time-varying input
    aux_check("time varying" + at, sys.particular_solution_time_varying(U, dt, terms),
              S.get<lean::Zonotope>("timeVarying"));
    // 3. the constant input
    const ConstantSolution P = sys.particular_solution_constant(U, dt, terms);
    const lean::Reply p = S.member("constant");
    aux_check("constant time point" + at, P.time_point, p.get<lean::Zonotope>("timePoint"));
    aux_check("constant interval" + at, P.time_interval, p.get<lean::Zonotope>("timeInterval"));
    aux_check("constant curvature" + at, P.input_curvature, p.get<lean::Zonotope>("curvature"));
    // 4. both together
    const AffineSolution F = sys.affine_solution(X, u, dt, terms);
    const lean::Reply f = Su.member("affine");
    aux_check("affine time point" + at, F.time_point, f.get<lean::Zonotope>("timePoint"));
    aux_check("affine interval" + at, F.time_interval, f.get<lean::Zonotope>("timeInterval"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("linearSys.stepSolutions")) {
        return 0;
    }
    oracle::run("linearSys.stepSolutions", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 4; ++n) {
            for (int rep = 0; rep < 3; ++rep) {
                aux_compare(rnd, rnd.matrix(n, n), rnd.zonotope(n, 2), " random");
            }
        }
        // a singular matrix: the integral is the series
        const Tensor N = Tensor::from_data({0.0, 1.0, 0.0, 0.0}, {2, 2});
        aux_compare(rnd, N, rnd.zonotope(2, 2), " singular");
        // the input set of the origin adds nothing
        aux_compare(rnd, rnd.matrix(3, 3), Zonotope::origin(3), " no input");
    });
    return test::finish("lean linear sys step solutions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
