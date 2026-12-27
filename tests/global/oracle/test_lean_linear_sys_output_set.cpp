// test_lean_linear_sys_output_set - the output set y = C x of a reachable set against CORALean
//
// The oracle's outputSet is C R + D U + k; with no input (the input dimension 0) and no offset it
// is C R, which CORA.cpp's output_set maps over every set of the reachable set, in continuous and
// discrete time. In discrete time also with D, k and the noise F V (CORA.cpp's continuous
// linear system has none of them).

// Authors:       Claude Sonnet 5.5
// Written:       13-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/outputSet.m
// ORACLE: contDynamics/@linearSysDT/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "linear_sys_terms_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <optional>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.outputSet", [](test::oracle::Random &rnd) {
        for (const auto &[n, p, m] : {std::tuple{2, 1, 3}, {3, 2, 4}, {5, 5, 9}}) {
            const Tensor A = rnd.matrix(n, n), C = rnd.matrix(p, n);
            const Zonotope R = rnd.zonotope(n, m);
            const LinearSys sys(A, Tensor::zeros({n, 0}), C);
            ReachSet<> set;
            set.time_interval.push_back(R);
            test::oracle::check(sys.output_set(set).time_interval[0],
                                lean::LinearSys(A, std::nullopt, C).output_set(R));
            // in discrete time the same output, of the set of every time point
            const LinearSysDT discrete(A, Tensor::zeros({n, 0}), std::nullopt, C, std::nullopt,
                                       std::nullopt, std::nullopt, std::nullopt, 0.1);
            ReachSet<> points;
            points.time_point.push_back(R);
            test::oracle::check(discrete.output_set(points, ReachProblem<>{}).time_point[0],
                                lean::LinearSys(A, std::nullopt, C).output_set(R));
        }
    });
    // discrete time with a feedthrough D, an offset k and noise F V, with and without an input set
    test::oracle::run("linearSys.outputSet", [](test::oracle::Random &rnd) {
        for (const auto &[n, p, m] : {std::tuple{2, 1, 3}, {3, 2, 4}, {5, 5, 9}}) {
            const Tensor A = rnd.matrix(n, n), B = rnd.matrix(n, 2), C = rnd.matrix(p, n);
            const Tensor D = rnd.matrix(p, 2), k = rnd.point(p), F = rnd.matrix(p, 3);
            const Zonotope R = rnd.zonotope(n, m), V = rnd.zonotope(3, 4);
            const LinearSysDT sys(A, B, std::nullopt, C, D, k, std::nullopt, F, 0.1);
            for (const bool set : {true, false}) {
                for (const bool noisy : {true, false}) {
                    ReachProblem<> problem;
                    problem.input = rnd.point(2);
                    if (set) {
                        problem.input_set = rnd.zonotope(2, 3);
                    }
                    if (noisy) {
                        problem.noise_set = V;
                    }
                    // the oracle takes the inputs of the step as one set
                    const Zonotope U = set ? *problem.input_set + *problem.input
                                           : Zonotope(*problem.input, D.zeros_like({0, 2}));
                    std::vector<lean::Operand> operands{
                        {"A", lean::Tensor::from(A)}, {"B", lean::Tensor::from(B)},
                        {"C", lean::Tensor::from(C)}, {"D", lean::Tensor::from(D)},
                        {"k", lean::Tensor::from(k)}, {"F", lean::Tensor::from(F)},
                        {"R", lean::Zonotope(R)},     {"U", lean::Zonotope(U)}};
                    if (noisy) {
                        operands.push_back({"V", lean::Zonotope(V)});
                    }
                    test::oracle::check(
                        sys.output_set(R, problem, 0),
                        lean::ask("linearSys.outputSet", operands).get<lean::Zonotope>("Z"));
                }
            }
        }
    });
    // a feedthrough, an offset and a noise in continuous time
    test::oracle::run("linearSys.outputSet", [](test::oracle::Random &rnd) {
        const LinearSys sys = test::oracle::random_linear_system(rnd);
        const Zonotope R = rnd.zonotope(3, 5);
        const ReachProblem<> problem{.input_set = rnd.zonotope(2, 4),
                                     .noise_set = rnd.zonotope(3, 2)};
        ReachSet<> set;
        set.time_interval.push_back(R);
        std::vector<lean::Operand> operands = test::oracle::operands_of(sys);
        operands.push_back({"R", lean::Zonotope(R)});
        operands.push_back({"U", lean::Zonotope(*problem.input_set)});
        operands.push_back({"V", lean::Zonotope(*problem.noise_set)});
        test::oracle::check(sys.output_set(set, problem).time_interval[0],
                            lean::ask("linearSys.outputSet", operands).get<lean::Zonotope>("Z"));
    });
    return test::finish("lean linear_sys output_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
