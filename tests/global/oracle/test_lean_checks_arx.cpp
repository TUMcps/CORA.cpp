// test_lean_checks_arx - the input-output model of a discrete-time system
//
// LinearSysDT::linear_arx uses an observer (a pseudoinverse) or the characteristic polynomial. The
// oracle takes the matrices of the model and accepts them if the free response and the Markov
// parameters of the system are those of the model, decided exactly up to the tolerance.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSysDT/linearARX.m [checked]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::dynamics;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrices of a stack (k, a, b) on the wire, one list of rows each.
Json aux_lags(const Tensor &M) {
    Json out = Json::array();
    for (int64_t i = 0; i < M.size(0); ++i) {
        out.push(rows(M.slice(0, i, i + 1).squeeze(0)));
    }
    return out;
}

/// The request of global.checkArxModel for the system with the input [u; w; v].
Json aux_request(const Tensor &A, const Tensor &B, const Tensor &C, const Tensor &D,
                 const Tensor &A_bar, const Tensor &B_bar) {
    return Json::object()
        .set("n", Json(A.size(0)))
        .set("nIn", Json(B.size(1)))
        .set("nOut", Json(C.size(0)))
        .set("p", Json(A_bar.size(0)))
        .set("A", rows(A))
        .set("B", rows(B))
        .set("C", rows(C))
        .set("D", rows(D))
        .set("Abar", aux_lags(A_bar))
        .set("Bbar", aux_lags(B_bar))
        .set("tol", num(kTol));
}

/// The model of each method is accepted, one with another coefficient is not.
void aux_models(oracle::Random &rnd) {
    const int64_t n = 3, q = 2, m = 1;
    const Tensor A = rnd.matrix(n, n) * 0.4, B = rnd.matrix(n, m), C = rnd.matrix(q, n);
    const Tensor D = rnd.matrix(q, m), E = rnd.matrix(n, 1), F = rnd.matrix(q, 1);
    const LinearSysDT sys(A, B, std::nullopt, C, D, std::nullopt, E, F, 0.1);
    // the input [u; w; v] of the model
    const Tensor B_all = Tensor::concat({B, E, A.zeros_like({n, 1})}, 1);
    const Tensor D_all = Tensor::concat({D, A.zeros_like({q, 1}), F}, 1);
    for (const std::string method : {"observer", "cayley_hamilton"}) {
        const LinearARX arx = sys.linear_arx(method);
        yes(method, "global.checkArxModel",
            aux_request(A, B_all, C, D_all, arx.A_bar(), arx.B_bar()));
        no(method + ", another input coefficient", "global.checkArxModel",
           aux_request(A, B_all, C, D_all, arx.A_bar(), arx.B_bar() * 1.001));
        no(method + ", another output coefficient", "global.checkArxModel",
           aux_request(A, B_all, C, D_all, arx.A_bar() * 1.001, arx.B_bar()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("global.checkArxModel")) {
        return test::finish("lean checks of ARX models");
    }
    oracle::run("global.checkArxModel", aux_models);
    return test::finish("lean checks of ARX models");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
