// test_lean_zonotope_zonotope_norm - the norm whose unit ball is a zonotope against CORALean
//
// Bit for bit: with checked linear programs Zonotope::zonotope_norm is the lower bound that the
// oracle's LinProg.certify (op global.linprog with certify) proves for the program min s,
// G beta = p, |beta|_inf <= s, and infinite where it proves that p is out of reach. The rows of G
// and p have the size one, as the program takes them; at another power of two of p the norm is the
// same multiple. Dimensions 1 to 4, as many generators as dimensions and more, the origin, a point
// outside the plane of the generators.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/zonotopeNorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The numbers for the wire, the negative infinity as "-inf".
Json aux_scalars(const std::vector<double> &v) {
    Json out = Json::array();
    for (const double x : v) {
        out.push(std::isinf(x) ? Json(x > 0 ? "inf" : "-inf") : Json(lean::Tensor::encode(x)));
    }
    return out;
}

/// The values times the power of two that brings the largest to [1, 2); zeros stay.
std::vector<double> aux_unit_size(std::vector<double> v) {
    double largest = 0;
    for (const double x : v) {
        largest = std::max(largest, std::abs(x));
    }
    for (double &x : v) {
        x = largest > 0 ? std::ldexp(x, -std::ilogb(largest)) : x;
    }
    return v;
}

/// The oracle's norm of p for the generators G (rows of m numbers): the proved lower bound of the
/// program in (s, beta), infinite where it is proved empty.
double aux_norm(const std::vector<std::vector<double>> &G, const std::vector<double> &p) {
    const std::size_t m = G.front().size(), n = m + 1;
    // G beta = p
    std::vector<double> Aeq;
    for (const std::vector<double> &row : G) {
        Aeq.push_back(0.0);
        Aeq.insert(Aeq.end(), row.begin(), row.end());
    }
    // beta_j <= s and -beta_j <= s
    std::vector<double> Aineq(2 * m * n, 0.0), cost(n, 0.0);
    for (std::size_t j = 0; j < 2 * m; ++j) {
        Aineq[j * n] = -1.0;
        Aineq[j * n + 1 + j / 2] = j % 2 == 0 ? 1.0 : -1.0;
    }
    cost[0] = 1.0;
    Json costs = Json::array();
    costs.push(aux_scalars(cost));
    // the request, checked
    Json request = Json::object();
    request.set("op", "global.linprog")
        .set("dtype", lean::dtype())
        .set("certify", true)
        .set("n", int(n))
        .set("Aineq", aux_scalars(Aineq))
        .set("bineq", aux_scalars(std::vector<double>(2 * m, 0.0)))
        .set("Aeq", aux_scalars(Aeq))
        .set("beq", aux_scalars(p))
        .set("lb", aux_scalars({}))
        .set("ub", aux_scalars({}))
        .set("costs", std::move(costs));
    // infinite if proved empty, else the bound
    const Json reply = lean::call(request);
    const Json &r = reply.at("results")[0];
    if (r.at("empty").boolean) {
        return kInf;
    }
    test::check(!r.at("lower").is_null(), "zonotopeNorm: the oracle proves a bound");
    return r.at("lower").is_null() ? 0.0 : lean::Tensor::decode(r.at("lower").text);
}

/// The norms of p, 8 p and p / 4 against the oracle's; the rows of G and p of the size one.
void aux_check(const std::vector<std::vector<double>> &G, const std::vector<double> &p,
               const std::string &what) {
    const int64_t n = int64_t(G.size()), m = int64_t(G.front().size());
    std::vector<double> flat;
    for (const std::vector<double> &row : G) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    const Zonotope Z(Tensor::zeros({n}), Tensor::from_data(flat, {n, m}).matrix_transpose());
    const double theirs = aux_norm(G, p);
    for (const double factor : {1.0, 8.0, 0.25}) {
        const double mine = Z.zonotope_norm(Tensor::from_data(p, {n}) * factor).item();
        test::check(mine == theirs * factor, what + ": " + std::to_string(mine) + " against " +
                                                 std::to_string(theirs * factor));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the programs checked on every pass, off the lean backend too
    const LinProgCheckScope on("on");
    oracle::run("global.linprog", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3, 4}) {
            for (const int64_t extra : {0, 1, 3}) {
                const std::string what =
                    "zonotopeNorm " + std::to_string(n) + "x" + std::to_string(n + extra);
                std::vector<std::vector<double>> G;
                G.reserve(std::size_t(n));
                for (int64_t i = 0; i < n; ++i) {
                    G.push_back(aux_unit_size(rnd.point(n + extra).data()));
                }
                // random points, and the origin
                for (int k = 0; k < 3; ++k) {
                    aux_check(G, aux_unit_size(rnd.point(n).data()), what);
                }
                aux_check(G, std::vector<double>(std::size_t(n), 0.0), what + ", the origin");
                // no generator reaches the last coordinate: points in the plane and outside it
                G.back().assign(G.back().size(), 0.0);
                std::vector<double> p = rnd.point(n).data();
                aux_check(G, aux_unit_size(p), what + ", out of reach");
                p.back() = 0.0;
                aux_check(G, aux_unit_size(p), what + ", in the plane");
            }
        }
    });
    return test::finish("lean zonotope zonotope_norm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
