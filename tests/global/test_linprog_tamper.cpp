// test_linprog_tamper - wrong answers of linprog, injected, give a sound result or an error
//
// Property: with every answer of linprog replaced by a wrong one (NaN, Inf, a point outside, a
//           wrong optimum, wrong signs, "infeasible", no multipliers, "optimal" without a point)
//           and the programs checked, the
//           bounds of linprog_certify, of a polytope and of a constrained zonotope still hold, a
//           set is not called empty or bounded, no hull loses a vertex, sets that meet are not
//           called disjoint, and a violated specification is not verified
// Regression: a point outside a hull by less than the solver's tolerance stays a vertex of it, and
//             a point inside is dropped

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/global/linprog
// PROPERTY: coracpp/polytope/solver_programs
// PROPERTY: coracpp/polytope/hull

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "global/priv_linprog.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// A wrong answer and its name.
struct Wrong {
    std::string name;
    std::function<void(const LinProg &, LinProgResult &)> change;
};

/// Every entry of the point and the multipliers set to v, the value too.
std::function<void(const LinProg &, LinProgResult &)> aux_all_to(double v) {
    return [v](const LinProg &, LinProgResult &r) {
        r.status = LinProgResult::Status::optimal;
        r.fval = v;
        std::fill(r.x.begin(), r.x.end(), v);
        std::fill(r.dual_ineq.begin(), r.dual_ineq.end(), v);
        std::fill(r.dual_eq.begin(), r.dual_eq.end(), v);
    };
}

/// The wrong answers.
std::vector<Wrong> aux_wrong() {
    // every entry set to one number, then answers that are wrong in one way
    return {
        {"nan", aux_all_to(kNaN)},
        {"inf", aux_all_to(kInf)},
        {"-inf", aux_all_to(-kInf)},
        {"zero", aux_all_to(0.0)},
        {"a point outside",
         [](const LinProg &lp, LinProgResult &r) {
             r.status = LinProgResult::Status::optimal;
             r.x.assign(std::size_t(lp.n), 1e6);
         }},
        {"a wrong optimum",
         [](const LinProg &, LinProgResult &r) {
             r.fval -= 1.0;
             for (double &v : r.x) {
                 v *= 0.5;
             }
         }},
        // the point, the multipliers and the value with the other sign
        {"wrong signs",
         [](const LinProg &, LinProgResult &r) {
             r.fval = -r.fval;
             for (std::vector<double> *v : {&r.x, &r.dual_ineq, &r.dual_eq}) {
                 for (double &e : *v) {
                     e = -e;
                 }
             }
         }},
        {"infeasible", [](const LinProg &, LinProgResult &r) { r = LinProgResult{}; }},
        {"unbounded",
         [](const LinProg &, LinProgResult &r) {
             r = LinProgResult{};
             r.status = LinProgResult::Status::unbounded;
         }},
        {"no multipliers",
         [](const LinProg &, LinProgResult &r) {
             r.dual_ineq.clear();
             r.dual_eq.clear();
         }},
        // "optimal" without a point, a value or multipliers
        {"an empty point",
         [](const LinProg &, LinProgResult &r) {
             r = LinProgResult{};
             r.status = LinProgResult::Status::optimal;
         }},
        {"large multipliers",
         [](const LinProg &, LinProgResult &r) {
             std::fill(r.dual_ineq.begin(), r.dual_ineq.end(), 1e308);
             std::fill(r.dual_eq.begin(), r.dual_eq.end(), -1e308);
         }},
    };
}

/// The answers replaced for the lifetime of the object.
struct Tampered {
    explicit Tampered(const Wrong &w) { cora::detail::priv_tamper_linprog(w.change); }
    ~Tampered() { cora::detail::priv_tamper_linprog({}); }
    Tampered(const Tampered &) = delete;
    Tampered &operator=(const Tampered &) = delete;
};

/// Runs body under every wrong answer; an error is a sound outcome.
void aux_under_every(const std::function<void(const std::string &)> &body) {
    for (const Wrong &w : aux_wrong()) {
        const Tampered tampered(w);
        try {
            body(w.name);
        } catch (const Error &) {
            continue; // refused: nothing is claimed
        }
    }
}

/// The square [0, 1] x [2, 3] as halfspaces.
Polytope aux_square() {
    return {Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
            Tensor::from_data({1.0, 0.0, 3.0, -2.0}, {4})};
}

/// The bounds that linprog_certify proves over {0 <= x <= 1, x + y = 1, 0 <= y <= 1}.
void certificates() {
    LinProg lp;
    lp.n = 2;
    lp.Aeq = {1.0, 1.0};
    lp.beq = {1.0};
    lp.lb = {0.0, 0.0};
    lp.ub = {1.0, 1.0};
    aux_under_every([&](const std::string &w) {
        // the minimum of x - y is -1
        const LinProgCertificate q = linprog_certify(lp, {{1.0, -1.0}}).front();
        check(!q.lower || *q.lower <= -1.0, w + ": the lower bound holds");
        check(!q.upper || *q.upper >= -1.0, w + ": the upper bound holds");
        check(!q.empty, w + ": the program is not empty");
    });
}

/// The bounds, the emptiness and the boundedness of a polytope.
void polytopes() {
    aux_under_every([](const std::string &w) {
        const Polytope P = aux_square();
        const Interval I = P.interval();
        const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
        check(lo[0] <= 0.0 && lo[1] <= 2.0 && hi[0] >= 1.0 && hi[1] >= 3.0,
              w + ": the enclosure holds the square");
        check(!priv_polytope_is_empty(P), w + ": the square is not empty");
        const HostH H = priv_host_h(P.constraints());
        check(priv_chebyshev_center(H).has_value(), w + ": no center missing by a false empty");
        // a halfplane is never called bounded
        const HostH half{2, {{1.0, 0.0}}, {1.0}, {}, {}};
        check(!priv_solver_bounded(half), w + ": a halfplane is not bounded");
    });
}

/// The extreme points of a cloud always hold its corners, random points inside the square and just
/// outside it included.
void hulls() {
    Rng rng(4);
    Rows points = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}};
    for (const double v : rng.uniform(6, 0.1, 0.9)) {
        points.push_back({v, 1.0 - 0.5 * v});
    }
    const Row outside = {1.0 + rng.uniform(1, 1e-12, 1e-3)[0], 0.5};
    aux_under_every([&](const std::string &w) {
        const std::vector<int64_t> kept = priv_extreme_points(points);
        for (const int64_t corner : {0, 1, 2, 3}) {
            check(std::count(kept.begin(), kept.end(), corner) == 1,
                  w + ": the corner " + std::to_string(corner) + " stays");
        }
        check(!priv_in_hull(points, outside), w + ": a point outside is not in the hull");
    });
}

/// The enclosure of a cut constrained zonotope: {x in [-1, 1]^2 : x_0 + x_1 <= 0.5}.
void cuts() {
    const ConZonotope cz(Tensor::zeros({2}), Tensor::eye(2), Tensor::zeros({0, 2}),
                         Tensor::zeros({0}));
    const Polytope P(Tensor({{1.0, 1.0}}), Tensor::from_data({0.5}, {1}));
    aux_under_every([&](const std::string &w) {
        const Interval I = cz.cut(P).interval_cert();
        if (I.is_empty()) {
            check(false, w + ": the cut set is not empty");
            return;
        }
        // (-1, -1), (1, -1) and (-1, 1) are points of the cut set; NaN bounds nothing
        const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
        check(lo[0] <= -1.0 && lo[1] <= -1.0 && hi[0] >= 1.0 && hi[1] >= 1.0,
              w + ": the enclosure holds the cut set");
    });
}

/// Two zonotopes and boxes that meet are never called disjoint.
void meetings() {
    const Zonotope Z(Tensor::zeros({2}), Tensor({{1.0, 0.5}, {0.0, 1.0}}).matrix_transpose());
    const Interval near(Tensor({0.5, 0.5}), Tensor({3.0, 3.0}));
    aux_under_every([&](const std::string &w) {
        check(Z.is_intersecting(near, "exact"), w + ": the sets meet");
    });
}

/// A violated specification is never verified (RAND01, AFF), and a witness is checked.
void verifications() {
    const LinearSys sys(Tensor({{-4.762817785940338, 0.0548736150189329},
                                {-1.245752339867371, -3.8473970014254495}}),
                        Tensor::from_data({-0.3506721283791961, -0.4375638799088004}, {2, 1}),
                        Tensor({{0.4224086254951373, 0.5545747548982426},
                                {-0.4016921186719066, 0.8764091437460997}}));
    const ReachProblem<> params{Zonotope(Tensor({5.0, 5.0}), Tensor({{0.1419799422010266, 0.0},
                                                                     {0.0, 0.043810202342537075}})),
                                Zonotope(Tensor::from_data({-0.010285680851837772}, {1}),
                                         Tensor::from_data({2.212097470876556e-06}, {1, 1})),
                                1.7579573043734289};
    // the unsafe box [4.6, 5.5] x [2.4, 3], which the outputs hit
    const Specification hit = Specification::unsafe_set(
        Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                 Tensor::from_data({5.5, 3.0, -4.6, -2.4}, {4})));
    aux_under_every([&](const std::string &w) {
        const VerifyResult r = sys.verify(params, {hit}, alg::ReachAvoidZonotope{});
        check(!r.verified, w + ": the violated specification is not verified");
    });
}

/// The point just outside and the point inside, without a wrong answer.
void tolerance() {
    // (1 + 2^-40, 0.5) is outside the unit square by less than any tolerance of the solver
    const Rows points = {{0.0, 0.0}, {1.0, 0.0},           {0.0, 1.0},
                         {1.0, 1.0}, {1.0 + 0x1p-40, 0.5}, {0.25, 0.5}};
    const std::vector<int64_t> kept = priv_extreme_points(points);
    check(std::count(kept.begin(), kept.end(), 4) == 1, "a point outside by 2^-40 stays");
    check(std::count(kept.begin(), kept.end(), 5) == 0, "a point inside is dropped");
    check(!priv_in_hull({points[0], points[1], points[2], points[3]}, points[4]),
          "a point outside by 2^-40 is not in the hull");
    check(priv_in_hull(points, {0.3, 0.6}), "a point inside, weights not doubles, is in the hull");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const LinProgCheckScope on("on");
    certificates();
    polytopes();
    hulls();
    cuts();
    meetings();
    verifications();
    tolerance();
    return test::finish("linprog_tamper");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
