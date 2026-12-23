// test_lean_linear_sys_canonical_form - canonical_form and is_canonical_form against the oracle
//
// Bit for bit at nearest. The identity input matrix is
// not compared for is_canonical_form: the oracle has no noise matrix on the wire.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/canonicalForm.m
// ORACLE: contDynamics/@linearSys/isCanonicalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "oracle_testing.h"
#include "testing.h"

#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }

    // the input set is centered and mapped by B, the constant input is B (center + u_vec)
    test::oracle::run("linearSys.canonicalForm", [](test::oracle::Random &rnd) {
        const Tensor A = rnd.matrix(3, 3), B = rnd.matrix(3, 2), C = rnd.matrix(2, 3);
        const Zonotope U = rnd.zonotope(2, 4);
        const Tensor u_vec = rnd.matrix(2, 1);
        const CanonicalForm cf = LinearSys(A, B, C).canonical_form(U, u_vec);
        const lean::CanonicalForm reference = lean::LinearSys(A, B, C).canonical_form(U, u_vec);
        test::oracle::check(cf.U, reference.U);
        test::oracle::check(cf.u, reference.u);
    });

    // the input that the proven passes read (priv_canonical_input): the form at u = 0
    test::oracle::run("linearSys.canonicalForm", [](test::oracle::Random &rnd) {
        const Tensor A = rnd.matrix(3, 3), B = rnd.matrix(3, 2), C = rnd.matrix(2, 3);
        for (const Zonotope &U :
             {rnd.zonotope(2, 4), Zonotope(rnd.point(2), Tensor::zeros({0, 2}))}) {
            const cora::dynamics::CanonicalInput in =
                cora::dynamics::priv_canonical_input(LinearSys(A, B, C), U);
            const lean::CanonicalForm reference =
                lean::LinearSys(A, B, C).canonical_form(U, Tensor::zeros({2, 1}));
            test::oracle::check(in.u_trans, reference.u);
            test::oracle::check("GU", in.GU, reference.U.generators());
        }
    });

    test::oracle::run("linearSys.isCanonicalForm", [](test::oracle::Random &rnd) {
        const Tensor A = rnd.matrix(3, 3), B = rnd.matrix(3, 3);
        test::oracle::check(LinearSys(A).is_canonical_form(),
                            lean::LinearSys(A).is_canonical_form());
        test::oracle::check(LinearSys(A, B).is_canonical_form(),
                            lean::LinearSys(A, B, std::nullopt).is_canonical_form());
    });
    return test::finish("lean linearSys canonical form");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
