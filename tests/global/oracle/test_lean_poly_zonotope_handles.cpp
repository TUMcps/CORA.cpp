// test_lean_poly_zonotope_handles - the derivative handles of a PolyZonotope against the oracle
//
// Bit for bit at points: jacobianHandle, hessianHandle and addedTermsHessian against CORALean's
// expressions of the polynomial and their derivatives (polyZonotope.jacobianHandle and so on),
// along all factors and along some of them with parameters, and with a tolerance that leaves
// generators out.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/jacobianHandle.m [reals]
// ORACLE: contSet/@polyZonotope/hessianHandle.m [reals]
// ORACLE: contSet/@polyZonotope/addedTermsHessian.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using cora::tensor::Expr;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Matrix = std::vector<std::vector<Expr>>;
using Ids = std::vector<int64_t>;

/// A set of n coordinates with h generators over three factors (identifiers 4, 7, 9), exponents
/// from 0 to 3.
PolyZonotope aux_set(oracle::Random &rnd, int64_t n, int h) {
    Exponents E;
    for (int j = 0; j < h; ++j) {
        std::vector<int> e(3);
        for (int &x : e) {
            x = int(rnd.uniform(0.0, 3.999));
        }
        // no two columns alike and no constant: the constructor keeps every generator
        e[std::size_t(j % 3)] = 1 + j / 3;
        e[std::size_t((j + 1) % 3)] = j % 4;
        E.push_back(e);
    }
    return {rnd.point(n), rnd.matrix(h, n), Tensor::zeros({0, n}), E, Ids{4, 7, 9}};
}

/// The position of every factor of S in the variables.
Ids aux_positions(const PolyZonotope &S, const Ids &vars) {
    Ids out;
    for (const int64_t id : S.ids()) {
        out.push_back(std::find(vars.begin(), vars.end(), id) - vars.begin());
    }
    return out;
}

/// The handle M of CORA.cpp at random points of `count` variables against the oracle's `op`.
void aux_check(oracle::Random &rnd, const std::string &op, const PolyZonotope &S, const Matrix &M,
               const Ids &vars, int64_t d, double tol, std::size_t count) {
    std::vector<std::vector<double>> points(3, std::vector<double>(count));
    Json pts = Json::array();
    for (auto &pt : points) {
        for (double &v : pt) {
            v = rnd.uniform(-1.0, 1.0);
        }
        pts.push(lean::wire_scalars(pt));
    }
    // the set, the variable of every factor and the points
    const lean::Wire set{lean::PolyZonotope(S)};
    Json request = Json::object();
    request.set("op", "polyZonotope." + op).set("dtype", set.dtype).set("P", set.json);
    request.set("var", lean::Wire(aux_positions(S, vars)).json).set("d", lean::Wire(d).json);
    request.set("tol", lean::Wire(tol).json).set("points", pts);
    if (op == "addedTermsHessian") {
        request.set("first", lean::Wire(int64_t(vars.size())).json);
    }
    // every entry of the matrix at every point
    const Json reply = lean::call(request);
    for (std::size_t q = 0; q < points.size(); ++q) {
        test::check(reply.at("m")[q].size() == M.size(), op + ": the rows");
        for (std::size_t i = 0; i < M.size(); ++i) {
            const std::vector<double> theirs = lean::read_scalars(reply.at("m")[q][i]);
            test::check(theirs.size() == M[i].size(), op + ": the columns");
            for (std::size_t k = 0; k < M[i].size(); ++k) {
                test::check(M[i][k].eval(points[q]) == theirs[k],
                            op + " entry " + std::to_string(i) + "," + std::to_string(k));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // all factors; the factors 9 and 4 with the parameter 7
    const Ids all = {4, 7, 9}, diff = {9, 4}, param = {7}, vars = {9, 4, 7};
    oracle::run("polyZonotope.jacobianHandle", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return; // the values are compared on lean
        }
        for (const int h : {1, 4, 7}) {
            const PolyZonotope S = aux_set(rnd, 2, h);
            aux_check(rnd, "jacobianHandle", S, S.jacobian_handle(), all, 3, 0.0, 3);
            aux_check(rnd, "jacobianHandle", S, S.jacobian_handle(diff, param), vars, 2, 0.0, 3);
        }
    });
    oracle::run("polyZonotope.hessianHandle", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (const int h : {1, 4, 7}) {
            const PolyZonotope S = aux_set(rnd, 1, h);
            aux_check(rnd, "hessianHandle", S, S.hessian_handle(), all, 3, 0.0, 3);
            aux_check(rnd, "hessianHandle", S, S.hessian_handle(diff, param, 0.3), vars, 2, 0.3, 3);
        }
    });
    oracle::run("polyZonotope.addedTermsHessian", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (const int h : {1, 4, 7}) {
            // the points hold the variables and after them the two weights
            const PolyZonotope S = aux_set(rnd, 2, h);
            aux_check(rnd, "addedTermsHessian", S, S.added_terms_hessian(), all, 3, 0.0, 5);
            aux_check(rnd, "addedTermsHessian", S, S.added_terms_hessian(diff, param, 0.3), vars, 2,
                      0.3, 5);
        }
    });
    return test::finish("lean poly zonotope handles");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
