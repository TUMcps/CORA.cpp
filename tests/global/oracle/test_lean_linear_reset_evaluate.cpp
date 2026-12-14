// test_lean_linear_reset_evaluate - LinearReset::evaluate against the CORALean oracle
//
// The image A X + B U + c is the oracle's zonotope.mtimes and zonotope.plus, in that order (as
// CORALean's Transition.jumpFloat, the reset W Rg plus the point w).

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@linearReset/evaluate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/global/oracle/location.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <utility>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // the reset of a state set, then with an input set, on two sizes
    test::oracle::run("resetEvaluate", [](test::oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 12}}) {
            const Zonotope X = rnd.zonotope(n, m), U = rnd.zonotope(2, 2);
            const Tensor A = rnd.matrix(n, n), B = rnd.matrix(n, 2), c = rnd.vector(n);
            const lean::Zonotope point(c, c.zeros_like({n, 0}));
            const LinearReset plain(A, std::nullopt, c.squeeze(-1)),
                with_input(A, B, c.squeeze(-1));
            test::oracle::check(plain.evaluate(X).as<Zonotope>(),
                                lean::Zonotope(X).linear_map(A).plus(point));
            // transition.jump: the point is a zonotope with n zero generators, which CORA.cpp omits
            const Zonotope Y = plain.evaluate(X).as<Zonotope>();
            const lean::Zonotope jump = lean::Transition::jump(A, c, X);
            const Tensor jg = jump.generators().gather();
            const int64_t kept = Y.nr_generators();
            test::oracle::check("transition.jump.c", Y.center().expand_dims(-1),
                                jump.center().gather());
            test::oracle::check("transition.jump.G", Y.generators().matrix_transpose(),
                                jg.slice(-1, 0, kept));
            test::check(jg.slice(-1, kept, jg.shape()[1]).abs().sum().item() == 0,
                        "transition.jump: the other generators are zero");
            test::oracle::check(
                with_input.evaluate(X, U).as<Zonotope>(),
                lean::Zonotope(X).linear_map(A).plus(lean::Zonotope(U).linear_map(B)).plus(point));
        }
    });
    return test::finish("lean linear_reset evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
