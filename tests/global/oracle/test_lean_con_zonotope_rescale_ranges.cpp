// test_lean_con_zonotope_rescale_ranges - the ranges of the factors of rescale against CORALean
//
// Both methods of ConZonotope::rescale end to end, bit for bit at nearest: "exact" takes the ranges
// of the factors from the certified programs of the factor polytope, which go to CORALean's
// LinProg.certify (op global.linprog with certify: emptiness by Farkas, the proved bounds of the
// unit costs, infinite where none is proved), and rescales at them (conZonotope.rescale); "iter" is
// CORALean's ConZonotope.rescaleIterFloat (op conZonotope.rescaleIter). Sets with identity blocks
// and dense constraints, ones with dependent rows or zero columns, ranges that are narrowed and an
// empty one.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@conZonotope/rescale.m
// ORACLE: contSet/@conZonotope/private/priv_ksi_optimizer.m
// ORACLE: contSet/@conZonotope/private/priv_ksi_iterative.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "oracle_testing.h"
#include "sets/con_zonotope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::LinProg;
using cora::Tensor;
using cora::sets::ConZonotope;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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
        return j.text == "inf" ? std::numeric_limits<double>::infinity()
                               : -std::numeric_limits<double>::infinity();
    }
    return cora::lean::Tensor::decode(j.text);
}

/// Whether two lists are equal bit for bit up to the sign of zero.
bool aux_same(const std::vector<double> &a, const std::vector<double> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])))) {
            return false;
        }
    }
    return true;
}

/// Whether CORA.cpp's set is the oracle's: the center, the generators and the constraints, bit
/// for bit up to the sign of zero (a factor whose range is a point scales its generator by +0).
bool aux_same(const ConZonotope &cz, const cora::lean::ConZonotope &lz) {
    const ConZonotope o = lz.nominal();
    return cz.generators().shape() == o.generators().shape() && cz.A().shape() == o.A().shape() &&
           aux_same(cz.c().data(), o.c().data()) &&
           aux_same(cz.generators().data(), o.generators().data()) &&
           aux_same(cz.A().data(), o.A().data()) && aux_same(cz.b().data(), o.b().data());
}

/// The oracle's emptiness and ranges of the factors, certified: the program of the factor polytope
/// with no cost, then e_j and -e_j for every factor.
struct Ranges {
    bool empty;
    std::vector<double> lo, hi;
};

Ranges aux_lp_ranges(const LinProg &lp) {
    // no cost, then both unit costs of every factor
    Json costs = Json::array();
    costs.push(aux_scalars(std::vector<double>(std::size_t(lp.n), 0.0)));
    for (int j = 0; j < lp.n; ++j) {
        for (double s : {1.0, -1.0}) {
            std::vector<double> f(std::size_t(lp.n), 0.0);
            f[std::size_t(j)] = s;
            costs.push(aux_scalars(f));
        }
    }
    // the program of the factor polytope
    Json request = Json::object();
    request.set("op", "global.linprog")
        .set("dtype", cora::lean::dtype())
        .set("n", lp.n)
        .set("Aineq", aux_scalars(lp.Aineq))
        .set("bineq", aux_scalars(lp.bineq))
        .set("Aeq", aux_scalars(lp.Aeq))
        .set("beq", aux_scalars(lp.beq))
        .set("lb", aux_scalars(lp.lb))
        .set("ub", aux_scalars(lp.ub))
        .set("costs", std::move(costs))
        .set("certify", true);
    const Json reply = cora::lean::call(request);
    // empty if proved so; the ranges are the proved bounds of the unit costs, else infinite
    const Json &r = reply.at("results");
    const double inf = std::numeric_limits<double>::infinity();
    Ranges out{r[0].at("empty").boolean, {}, {}};
    for (int j = 0; j < lp.n; ++j) {
        const Json &low = r[1 + 2 * std::size_t(j)].at("lower");
        const Json &high = r[2 + 2 * std::size_t(j)].at("lower");
        out.lo.push_back(low.is_null() ? -inf : aux_read(low));
        out.hi.push_back(high.is_null() ? inf : -aux_read(high));
    }
    return out;
}

/// Whether rescale(method) raises.
bool aux_raises(const ConZonotope &cz, const std::string &method) {
    try {
        (void)cz.rescale(method);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

/// "exact": the ranges of the programs, then the rescaling at them.
void aux_exact(const std::string &what, const ConZonotope &cz) {
    const cora::sets::HostConZonotope H = cora::sets::priv_host_con_zonotope(cz);
    const Ranges r = aux_lp_ranges(H.factors.program());
    test::check(aux_raises(cz, "exact") == r.empty, what + ": exact raises iff empty");
    if (r.empty) {
        return;
    }
    // the ranges themselves, then the set
    const auto [lo, hi] = cora::sets::priv_factor_ranges(H);
    test::check(aux_same(lo, r.lo) && aux_same(hi, r.hi), what + ": exact ranges");
    const int64_t m = H.m;
    const cora::lean::ConZonotope lz = cora::lean::ConZonotope(cz).rescale(
        Tensor::from_data(r.lo, {m}), Tensor::from_data(r.hi, {m}));
    test::check(aux_same(cz.rescale("exact"), lz), what + ": exact rescaled set");
}

/// "iter": CORALean's proven pass and rescaling.
void aux_iter(const std::string &what, const ConZonotope &cz) {
    const std::optional<cora::lean::ConZonotope> theirs =
        cora::lean::ConZonotope(cz).rescale_iter(cora::machine_eps());
    test::check(aux_raises(cz, "iter") == !theirs, what + ": iter raises iff empty");
    if (theirs) {
        test::check(aux_same(cz.rescale("iter"), *theirs), what + ": iter rescaled set");
    }
}

/// A set with dense constraints through a point of the unit box (or outside it, if far).
ConZonotope aux_dense(oracle::Random &rnd, int64_t n, int64_t m, int64_t p, double far) {
    std::vector<double> xi(static_cast<std::size_t>(m)), b(static_cast<std::size_t>(p), 0.0);
    for (double &x : xi) {
        x = rnd.uniform(-0.6, 0.6) * far;
    }
    const Tensor A = rnd.matrix(p, m);
    const std::vector<double> a = A.data();
    for (int64_t i = 0; i < p; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            b[std::size_t(i)] += a[std::size_t(i * m + j)] * xi[std::size_t(j)];
        }
    }
    return {rnd.vector(n).squeeze(-1), rnd.matrix(m, n), A, Tensor::from_data(b, {p})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("conZonotope.rescaleIter", [](oracle::Random &rnd) {
        // the lean backend only: the rescaling sums on it
        if (oracle::pass() != "lean") {
            return;
        }
        // identity blocks, then dense constraints, then an empty set
        for (const auto &[m, p] :
             std::vector<std::pair<int64_t, int64_t>>{{4, 2}, {6, 3}, {5, 1}}) {
            const ConZonotope cz = rnd.con_zonotope(3, m, p);
            const std::string what = "blocks " + std::to_string(m) + "/" + std::to_string(p);
            aux_exact(what, cz);
            aux_iter(what, cz);
        }
        for (const auto &[m, p] :
             std::vector<std::pair<int64_t, int64_t>>{{4, 2}, {6, 4}, {3, 3}}) {
            const ConZonotope cz = aux_dense(rnd, 2, m, p, 1.0);
            const std::string what = "dense " + std::to_string(m) + "/" + std::to_string(p);
            aux_exact(what, cz);
            aux_iter(what, cz);
        }
        // a dependent row and a factor without a constraint: pivots are skipped
        const ConZonotope dependent(rnd.vector(2).squeeze(-1), rnd.matrix(3, 2),
                                    Tensor::from_data({1, 1, 0, 2, 2, 0}, {2, 3}),
                                    Tensor::from_data({0.5, 1.0}, {2}));
        aux_exact("dependent", dependent);
        aux_iter("dependent", dependent);
        for (int k = 0; k < 10; ++k) {
            aux_iter("random " + std::to_string(k), aux_dense(rnd, 3, 7, 3, 1.0));
            aux_iter("blocks, random " + std::to_string(k), rnd.con_zonotope(3, 8, 3));
        }
        const ConZonotope far = aux_dense(rnd, 2, 3, 2, 20.0);
        aux_exact("far", far);
        aux_iter("far", far);
    });
    return test::finish("lean con zonotope rescale ranges");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
