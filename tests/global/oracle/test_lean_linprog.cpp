// test_lean_linprog - the dense linear program solver against CORALean
//
// linprog_costs against CORALean's linprogFloat (op global.linprog), bit for bit at nearest: the
// status, the minimizer, the value and the multipliers of every cost. The programs are those the
// benchmarks solve: support functions of polytopes (free variables, inequalities and equalities,
// a direction and its negation), the bounds of constrained zonotopes (factors in [-1, 1] under
// equalities), emptiness (no cost), Chebyshev centers (a nonnegative radius), one-sided bounds and
// negative right-hand sides, degenerate vertices, infeasible and unbounded programs, and the
// programs the solver refuses. The solver runs on the host, so every pass compares exactly.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/linprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::LinProg;
using cora::LinProgResult;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// A scalar for the wire: NaN is null, the infinities "inf" and "-inf".
Json aux_scalar(double x) {
    if (std::isnan(x)) {
        return Json();
    }
    if (std::isinf(x)) {
        return Json(x > 0 ? "inf" : "-inf");
    }
    return Json(cora::lean::Tensor::encode(x));
}

/// A list of scalars for the wire.
Json aux_scalars(const std::vector<double> &v) {
    Json out = Json::array();
    for (double x : v) {
        out.push(aux_scalar(x));
    }
    return out;
}

/// A scalar of the wire.
double aux_read(const Json &j) {
    if (j.is_null()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (j.text == "inf" || j.text == "-inf") {
        return j.text == "inf" ? kInf : -kInf;
    }
    return cora::lean::Tensor::decode(j.text);
}

/// Whether two doubles are equal, NaN equal to NaN.
bool aux_same(double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

/// Whether a list of the wire is v, entry by entry.
bool aux_same(const Json &j, const std::vector<double> &v) {
    if (j.size() != v.size()) {
        return false;
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!aux_same(aux_read(j[i]), v[i])) {
            return false;
        }
    }
    return true;
}

/// The name of a status, as the oracle writes it.
std::string aux_status(LinProgResult::Status s) {
    switch (s) {
    case LinProgResult::Status::optimal:
        return "optimal";
    case LinProgResult::Status::unbounded:
        return "unbounded";
    default:
        return "infeasible";
    }
}

/// linprog_costs(lp, costs) against the oracle: both raise, or every result is the same.
void aux_compare(const std::string &what, const LinProg &lp,
                 const std::vector<std::vector<double>> &costs) {
    // CORA.cpp's results, or its error
    std::vector<LinProgResult> rs;
    bool raised = false;
    try {
        rs = cora::linprog_costs(lp, costs);
    } catch (const std::exception &) {
        raised = true;
    }
    // the oracle's
    Json request = Json::object();
    Json cs = Json::array();
    for (const std::vector<double> &c : costs) {
        cs.push(aux_scalars(c));
    }
    request.set("op", "global.linprog")
        .set("dtype", cora::lean::dtype())
        .set("n", lp.n)
        .set("Aineq", aux_scalars(lp.Aineq))
        .set("bineq", aux_scalars(lp.bineq))
        .set("Aeq", aux_scalars(lp.Aeq))
        .set("beq", aux_scalars(lp.beq))
        .set("lb", aux_scalars(lp.lb))
        .set("ub", aux_scalars(lp.ub))
        .set("costs", std::move(cs));
    const Json reply = cora::lean::call(request);
    const bool lean_raised = !reply.at("raised").is_null();
    test::check(raised == lean_raised, what + ": both raise or neither");
    if (raised || lean_raised) {
        return;
    }
    // each cost: the status, the point, the value, the multipliers
    const Json &results = reply.at("results");
    test::check(results.size() == rs.size(), what + ": one result per cost");
    for (std::size_t k = 0; k < rs.size() && k < results.size(); ++k) {
        const Json &r = results[k];
        const std::string at = what + ", cost " + std::to_string(k);
        test::check(r.at("status").text == aux_status(rs[k].status), at + ": status");
        test::check(aux_same(r.at("x"), rs[k].x), at + ": minimizer");
        test::check(aux_same(aux_read(r.at("fval")), rs[k].fval), at + ": value");
        test::check(aux_same(r.at("dualIneq"), rs[k].dual_ineq), at + ": inequality multipliers");
        test::check(aux_same(r.at("dualEq"), rs[k].dual_eq), at + ": equality multipliers");
    }
}

/// n numbers of the standard normal distribution.
std::vector<double> aux_normal(oracle::Random &rnd, int n) {
    std::vector<double> v(n);
    for (double &x : v) {
        x = rnd.scalar();
    }
    return v;
}

/// The product of the rows (r, n) of A with x.
std::vector<double> aux_times(const std::vector<double> &A, const std::vector<double> &x) {
    const std::size_t n = x.size(), r = n == 0 ? 0 : A.size() / n;
    std::vector<double> b(r, 0.0);
    for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            b[i] += A[i * n + j] * x[j];
        }
    }
    return b;
}

/// The costs of a support function in each direction and its negation, and no cost.
std::vector<std::vector<double>> aux_directions(oracle::Random &rnd, int n, int count) {
    std::vector<std::vector<double>> costs;
    for (int k = 0; k < count; ++k) {
        std::vector<double> d = aux_normal(rnd, n);
        costs.push_back(d);
        for (double &x : d) {
            x = -x;
        }
        costs.push_back(d);
    }
    // the unit vectors, as the box of a polytope asks
    for (int j = 0; j < n; ++j) {
        std::vector<double> e(n, 0.0);
        e[j] = 1.0;
        costs.push_back(e);
    }
    costs.emplace_back();
    return costs;
}

/// A polytope A x <= b around a random center c: m random normals at random distances.
LinProg aux_polytope(oracle::Random &rnd, int n, int m) {
    LinProg lp;
    lp.n = n;
    lp.Aineq = aux_normal(rnd, n * m);
    const std::vector<double> c = aux_normal(rnd, n);
    lp.bineq = aux_times(lp.Aineq, c);
    for (double &b : lp.bineq) {
        b += rnd.uniform(0.2, 2.0);
    }
    return lp;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.linprog", [](oracle::Random &rnd) {
        // support functions of polytopes, with an equality through the center and without
        for (int n : {2, 3, 5}) {
            for (int m : {n + 1, 3 * n}) {
                LinProg lp = aux_polytope(rnd, n, m);
                aux_compare("polytope n = " + std::to_string(n) + ", m = " + std::to_string(m), lp,
                            aux_directions(rnd, n, 3));
                const std::vector<double> a = aux_normal(rnd, n);
                lp.Aeq = a;
                lp.beq = {aux_times(a, aux_normal(rnd, n))[0] * 0.01};
                aux_compare("polytope with an equality, n = " + std::to_string(n), lp,
                            aux_directions(rnd, n, 2));
            }
        }
        // the bounds of constrained zonotopes: factors in [-1, 1] under p equalities
        for (int h : {3, 6, 10}) {
            for (int p : {1, 2}) {
                LinProg lp;
                lp.n = h;
                lp.Aeq = aux_normal(rnd, p * h);
                std::vector<double> beta(h);
                for (double &x : beta) {
                    x = rnd.uniform(-0.5, 0.5);
                }
                lp.beq = aux_times(lp.Aeq, beta);
                lp.lb.assign(h, -1.0);
                lp.ub.assign(h, 1.0);
                const std::string at = "conZonotope h = " + std::to_string(h);
                aux_compare(at, lp, aux_directions(rnd, h, 2));
                // no factor meets the equalities: infeasible
                for (double &b : lp.beq) {
                    b = 10.0 * h;
                }
                aux_compare(at + ", infeasible", lp, aux_directions(rnd, h, 1));
            }
        }
        // emptiness: no cost, a feasible and an infeasible polytope
        {
            LinProg lp = aux_polytope(rnd, 3, 6);
            aux_compare("emptiness, feasible", lp, {{}});
            const std::vector<double> a = aux_normal(rnd, 3);
            for (double s : {1.0, -1.0}) {
                for (double x : a) {
                    lp.Aineq.push_back(s * x);
                }
                lp.bineq.push_back(-1.0);
            }
            aux_compare("emptiness, infeasible", lp, {{}, {1.0, 0.0, 0.0}});
        }
        // a Chebyshev center: the radius is a nonnegative variable of its own
        {
            const int n = 3, m = 7;
            LinProg P = aux_polytope(rnd, n, m);
            LinProg lp;
            lp.n = n + 1;
            for (int i = 0; i < m; ++i) {
                double norm = 0;
                for (int j = 0; j < n; ++j) {
                    lp.Aineq.push_back(P.Aineq[i * n + j]);
                    norm += P.Aineq[i * n + j] * P.Aineq[i * n + j];
                }
                lp.Aineq.push_back(std::sqrt(norm));
            }
            lp.bineq = P.bineq;
            lp.lb.assign(n + 1, -kInf);
            lp.lb[n] = 0.0;
            lp.ub.assign(n + 1, kInf);
            std::vector<double> f(n + 1, 0.0);
            f[n] = -1.0;
            aux_compare("Chebyshev center", lp, {f});
        }
        // one-sided and two-sided bounds and negative right-hand sides: rows that are flipped
        {
            LinProg lp = aux_polytope(rnd, 4, 6);
            lp.lb = {-kInf, 0.5, -2.0, -kInf};
            lp.ub = {1.0, kInf, 3.0, kInf};
            for (double &b : lp.bineq) {
                b -= 1.5;
            }
            aux_compare("mixed bounds", lp, aux_directions(rnd, 4, 3));
            lp.Aeq = aux_normal(rnd, 4);
            lp.beq = {-0.25};
            aux_compare("mixed bounds with an equality", lp, aux_directions(rnd, 4, 2));
        }
        // a degenerate vertex: many rows through the origin, ties in the ratio test
        {
            const int n = 3, m = 12;
            LinProg lp;
            lp.n = n;
            lp.Aineq = aux_normal(rnd, n * m);
            lp.bineq.assign(m, 0.0);
            lp.lb.assign(n, -1.0);
            lp.ub.assign(n, 1.0);
            aux_compare("degenerate vertex", lp, aux_directions(rnd, n, 3));
        }
        // an unbounded program and one without constraints
        {
            LinProg lp;
            lp.n = 2;
            lp.Aineq = {1.0, 0.0};
            lp.bineq = {1.0};
            aux_compare("unbounded", lp, {{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}});
            LinProg free;
            free.n = 2;
            aux_compare("no constraint", free, {{0.0, 0.0}, {1.0, 0.0}, {}});
        }
        // refused: a lower bound above its upper bound, no variable
        {
            LinProg lp;
            lp.n = 2;
            lp.lb = {0.0, 1.0};
            lp.ub = {1.0, 0.5};
            aux_compare("crossed bounds", lp, {{1.0, 1.0}});
            LinProg none;
            aux_compare("no variable", none, {{}});
        }
    });
    return test::finish("lean linprog");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
