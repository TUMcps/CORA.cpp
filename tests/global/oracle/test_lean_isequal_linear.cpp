// test_lean_isequal_linear - isequal, == and != of linear systems and linear resets
//
// CORALean runs the comparison generic in the scalar and proves at the reals that it answers
// whether every field agrees within the tolerance (`LinearSys.isequalFloat_iff`). A certificate of
// the kind `reals`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/isequal.m [reals]
// ORACLE: contDynamics/@linearSys/eq.m [reals]
// ORACLE: contDynamics/@linearSys/ne.m [reals]
// ORACLE: hybridDynamics/@linearReset/isequal.m [reals]
// ORACLE: hybridDynamics/@linearReset/eq.m [reals]
// ORACLE: hybridDynamics/@linearReset/ne.m [reals]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::dynamics;
namespace oracle = test::oracle;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The stored matrix under `name`, an offset as a column; nothing where the object has none.
void aux_set(Json &out, const char *name, const std::optional<Tensor> &x) {
    if (x) {
        out.set(name, wire(*x));
    }
}

Json aux_fields(const LinearSys &sys) {
    Json out = Json::object().set("A", wire(sys.A()));
    aux_set(out, "B", sys.B());
    aux_set(out, "c", sys.c());
    aux_set(out, "C", sys.C());
    aux_set(out, "D", sys.D());
    aux_set(out, "k", sys.k());
    aux_set(out, "E", sys.E());
    aux_set(out, "F", sys.F());
    return out;
}

Json aux_fields(const LinearReset &reset) {
    Json out = Json::object().set("A", wire(reset.A()));
    aux_set(out, "B", reset.B());
    aux_set(out, "c", reset.c());
    return out;
}

/// ==, != and isequal of the two objects against the oracle's verdict, at three tolerances.
template <class T>
void aux_compare(const std::string &op, const T &a, const T &b) {
    for (const double tol : {0.0, 1e-9, 0.5}) {
        const bool theirs =
            lean::ask(op.c_str(), {{"x", lean::Wire(aux_fields(a), oracle::dtype())},
                                   {"y", lean::Wire(aux_fields(b), oracle::dtype())},
                                   oracle::number("tol", tol)})
                .template get<bool>("value");
        test::check(a.isequal(b, tol) == theirs, op + ": isequal");
    }
    // the operators use the default tolerance
    const bool theirs =
        lean::ask(op.c_str(), {{"x", lean::Wire(aux_fields(a), oracle::dtype())},
                               {"y", lean::Wire(aux_fields(b), oracle::dtype())},
                               oracle::number("tol", resolve_tol(std::nullopt, a.A().dtype()))})
            .template get<bool>("value");
    test::check((a == b) == theirs && (a != b) == !theirs, op + ": == and !=");
}

/// x with one entry moved by `by`, relatively.
Tensor aux_moved(const Tensor &x, double by) { return x * (1.0 + by); }

void aux_systems(oracle::Random &rnd) {
    const Tensor A = rnd.matrix(3, 3), B = rnd.matrix(3, 2), c = rnd.point(3), C = rnd.matrix(2, 3),
                 k = rnd.point(2);
    const LinearSys sys(A, B, c, C);
    aux_compare<LinearSys>("linearSys.isequal", sys, sys);
    // equal within a tolerance, and not
    for (const double by : {1e-15, 1e-10, 0.1, 1.0}) {
        aux_compare<LinearSys>("linearSys.isequal", sys, LinearSys(aux_moved(A, by), B, c, C));
        aux_compare<LinearSys>("linearSys.isequal", sys, LinearSys(A, B, aux_moved(c, by), C));
    }
    // absent fields: an offset of zeros is none, the identity is the output matrix of none
    const Tensor I = A.eye_like(3), zero = c.zeros_like();
    aux_compare<LinearSys>("linearSys.isequal", LinearSys(A, B, std::nullopt, std::nullopt),
                           LinearSys(A, B, zero, I));
    aux_compare<LinearSys>("linearSys.isequal", sys, LinearSys(A, B, std::nullopt, C));
    aux_compare<LinearSys>("linearSys.isequal", sys, LinearSys(A, B, c, C, std::nullopt, k));
    aux_compare<LinearSys>("linearSys.isequal", LinearSys(A, B, c, C),
                           LinearSys(A, std::nullopt, c, C));
    aux_compare<LinearSys>("linearSys.isequal", sys, LinearSys(A, rnd.matrix(3, 1), c, C));
}

void aux_resets(oracle::Random &rnd) {
    const Tensor A = rnd.matrix(2, 3), B = rnd.matrix(2, 2), c = rnd.point(2);
    const LinearReset reset(A, B, c);
    aux_compare<LinearReset>("linearReset.isequal", reset, reset);
    for (const double by : {1e-15, 1e-10, 0.1}) {
        aux_compare<LinearReset>("linearReset.isequal", reset, LinearReset(aux_moved(A, by), B, c));
    }
    aux_compare<LinearReset>("linearReset.isequal", LinearReset(A, B),
                             LinearReset(A, B, c.zeros_like()));
    aux_compare<LinearReset>("linearReset.isequal", reset,
                             LinearReset(rnd.matrix(3, 3), std::nullopt));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("linearReset.isequal")) {
        return test::finish("lean isequal linear");
    }
    oracle::run("linearSys.isequal", aux_systems);
    oracle::run("linearReset.isequal", aux_resets);
    return test::finish("lean isequal linear");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
