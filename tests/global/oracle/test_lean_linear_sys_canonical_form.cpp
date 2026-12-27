// test_lean_linear_sys_canonical_form - canonical_form and is_canonical_form against the oracle
//
// Bit for bit at nearest. The identity input matrix is
// compared with the noise matrix F = I, which a system without noise does not need.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/canonicalForm.m
// ORACLE: contDynamics/@linearSys/isCanonicalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "linear_sys_terms_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <optional>
#include <vector>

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
    // every term, with a disturbance and a noise set and both constant parts
    test::oracle::run("linearSys.canonicalForm", [](test::oracle::Random &rnd) {
        const LinearSys sys = test::oracle::random_linear_system(rnd);
        const Zonotope U = rnd.zonotope(2, 4), W = rnd.zonotope(2, 3), V = rnd.zonotope(3, 2);
        const Tensor u_vec = rnd.matrix(2, 1), v_vec = rnd.matrix(3, 1);
        const CanonicalForm cf = sys.canonical_form(U, u_vec, W, V, v_vec);
        // the same request, the sets and the constant parts beside the system
        std::vector<lean::Operand> operands = test::oracle::operands_of(sys);
        operands.push_back({"U", lean::Zonotope(U)});
        operands.push_back({"uVec", lean::Tensor::from(u_vec)});
        operands.push_back({"W", lean::Zonotope(W)});
        operands.push_back({"V", lean::Zonotope(V)});
        operands.push_back({"vVec", lean::Tensor::from(v_vec)});
        const lean::Reply reply = lean::ask("linearSys.canonicalForm", operands);
        test::oracle::check(cf.U, reply.get<lean::Zonotope>("U"));
        test::oracle::check(cf.u, reply.get<lean::Interval>("u"));
        test::oracle::check(*cf.V, reply.get<lean::Zonotope>("V"));
        test::oracle::check(*cf.v, reply.get<lean::Interval>("v"));
    });
    // each other term by itself is no canonical form
    test::oracle::run("linearSys.isCanonicalForm", [](test::oracle::Random &rnd) {
        const Tensor A = rnd.matrix(3, 3), I = A.eye_like(), c = rnd.point(3);
        const std::optional<Tensor> none;
        for (const LinearSys &sys :
             {LinearSys(A, I, none, none, none, none, none, I),
              LinearSys(A, I, c, none, none, none, none, I),
              LinearSys(A, I, none, none, A, none, none, I),
              LinearSys(A, I, none, none, none, c, none, I),
              LinearSys(A, I, none, none, none, none, A, I),
              LinearSys(A, I, none, none, none, none, none, rnd.matrix(3, 2))}) {
            test::oracle::check(sys.is_canonical_form(), lean::ask("linearSys.isCanonicalForm",
                                                                   test::oracle::operands_of(sys))
                                                             .get<bool>("value"));
        }
    });
    return test::finish("lean linearSys canonical form");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
