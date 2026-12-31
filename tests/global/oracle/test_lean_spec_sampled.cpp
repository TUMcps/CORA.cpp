// test_lean_spec_sampled - steps, sampled time and stl2rtl against the CORALean oracle
//
// Bit for bit at nearest: random formulas over x1, x2 with nested until, release, finally,
// globally and next, their windows on and off the multiples of random time steps (0.1, 0.2, 0.25,
// 0.3), taken to multiples of the step, to sampled time, and to RTL with its clauses. A formula
// whose normal form is too large is refused on both sides.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: specification/@stl/consistentTimeStep.m [reals]
// ORACLE: specification/@stl/sampledTime.m [one-sided]
// ORACLE: specification/@stl/stl2rtl.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/analyzer.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::specification;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A whole number in [0, k).
int aux_pick(oracle::Random &rnd, int k) {
    return std::min(k - 1, static_cast<int>(rnd.uniform(0.0, static_cast<double>(k))));
}

/// The same wire form, under the name `what`.
void aux_same(const std::string &what, const cora::Json &mine, const cora::Json &theirs) {
    const bool ok = mine.dump() == theirs.dump();
    if (!ok) {
        std::cerr << "  " << what << ":\n    CORA.cpp " << mine.dump() << "\n    oracle   "
                  << theirs.dump() << "\n";
    }
    test::check(ok, what + ": the oracle's structure");
}

/// A random comparison over x1, x2.
Stl aux_leaf(oracle::Random &rnd, const std::vector<StlExpr> &x) {
    return aux_pick(rnd, 2) == 0 ? x[0] < rnd.scalar() : x[1] >= rnd.scalar();
}

/// A random window [a, b] in tenths up to 1, a <= b.
StlInterval aux_window(oracle::Random &rnd) {
    const int a = aux_pick(rnd, 6), b = a + aux_pick(rnd, 6);
    return {0.1 * a, 0.1 * b};
}

/// A random formula of the given temporal depth.
Stl aux_formula(oracle::Random &rnd, const std::vector<StlExpr> &x, int depth) {
    if (depth == 0) {
        return aux_pick(rnd, 3) == 0 ? aux_leaf(rnd, x).and_(aux_leaf(rnd, x)) : aux_leaf(rnd, x);
    }
    const Stl a = aux_formula(rnd, x, depth - 1);
    // one temporal operator, connective or negation
    switch (aux_pick(rnd, 8)) {
    case 7:
        return a.not_();
    case 0:
        return a.until(aux_formula(rnd, x, depth - 1), aux_window(rnd));
    case 1:
        return a.release(aux_formula(rnd, x, depth - 1), aux_window(rnd));
    case 2:
        return a.finally(aux_window(rnd));
    case 3:
        return a.globally(aux_window(rnd));
    case 4:
        return a.next(0.1 * aux_pick(rnd, 6));
    case 5:
        return a.and_(aux_formula(rnd, x, depth - 1));
    default:
        return a.or_(aux_formula(rnd, x, depth - 1));
    }
}

/// The formula with every window on multiples of 1/8 below 2, negations included; the steps of the
/// bounds must be exact, as the theorem of consistentTimeStep asks.
Stl aux_exact_formula(oracle::Random &rnd, const std::vector<StlExpr> &x, int depth, double dt) {
    if (depth == 0) {
        return aux_leaf(rnd, x);
    }
    const Stl a = aux_exact_formula(rnd, x, depth - 1, dt);
    const double from = aux_pick(rnd, 16) / 8.0, to = from + aux_pick(rnd, 16) / 8.0;
    // the theorem's hypotheses: the steps of a bound and the whole counts next to them are exact
    for (const double t : {from, to}) {
        const double v = (1.0 / dt) * t;
        test::check(v * dt == t && std::floor(v) * dt <= t && std::ceil(v) * dt >= t,
                    "consistentTimeStep: the steps are exact");
    }
    switch (aux_pick(rnd, 6)) {
    case 0:
        return a.not_();
    case 1:
        return a.until(aux_exact_formula(rnd, x, depth - 1, dt), {from, to});
    case 2:
        return a.release(aux_exact_formula(rnd, x, depth - 1, dt), {from, to});
    case 3:
        return a.finally({from, to});
    case 4:
        return a.globally({from, to});
    default:
        return a.next(from);
    }
}

/// The request of an op on phi with the step dt and CORA.cpp's tolerance of a whole step.
lean::Reply aux_ask(const char *op, const Stl &phi, double dt) {
    return lean::ask(op, {{"n", lean::Wire(2)},
                          {"phi", lean::Wire(lean::stl_json(phi), "")},
                          {"dt", lean::Wire(dt)},
                          {"tol", lean::Wire(numerics::kStepMultiple)}});
}

/// The RTL formula and its clauses in the wire form of the reply.
cora::Json aux_rtl(const std::pair<Rtl, std::vector<std::vector<Rtl>>> &res) {
    cora::Json clauses = cora::Json::array();
    for (const std::vector<Rtl> &clause : res.second) {
        cora::Json c = cora::Json::array();
        for (const Rtl &d : clause) {
            c.push(lean::rtl_json(d));
        }
        clauses.push(c);
    }
    cora::Json j = cora::Json::object();
    return j.set("clauses", clauses).set("psi", lean::rtl_json(res.first));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // consistentTimeStep where its theorem applies: steps and bounds on powers of two
    oracle::run("stl.consistentTimeStep", [](oracle::Random &rnd) {
        const std::vector<StlExpr> x = StlExpr::variables("x", 2);
        for (int trial = 0; trial < 60; ++trial) {
            const double dt = std::vector<double>{0.25, 0.5, 1.0}[aux_pick(rnd, 3)];
            const Stl phi = aux_exact_formula(rnd, x, 1 + aux_pick(rnd, 2), dt);
            aux_same("consistentTimeStep", lean::stl_json(phi.consistent_time_step(dt)),
                     aux_ask("stl.consistentTimeStep", phi, dt).get<cora::Json>("phi"));
        }
    });
    oracle::run("stl.stl2rtl", [](oracle::Random &rnd) {
        const std::vector<StlExpr> x = StlExpr::variables("x", 2);
        for (int trial = 0; trial < 40; ++trial) {
            const Stl phi = aux_formula(rnd, x, 1 + aux_pick(rnd, 2));
            const double dt = std::vector<double>{0.1, 0.2, 0.25, 0.3}[aux_pick(rnd, 4)];
            // the windows on multiples of the step, and the formula in sampled time
            aux_same("consistentTimeStep", lean::stl_json(phi.consistent_time_step(dt)),
                     aux_ask("stl.consistentTimeStep", phi, dt).get<cora::Json>("phi"));
            aux_same("sampledTime", lean::stl_json(phi.sampled_time(dt)),
                     aux_ask("stl.sampledTime", phi, dt).get<cora::Json>("phi"));
            // the RTL formula and its clauses, or a refusal on both sides
            bool refused = false;
            cora::Json mine;
            try {
                mine = aux_rtl(phi.stl2rtl(dt));
            } catch (const std::exception &) {
                refused = true;
            }
            try {
                const lean::Reply r = aux_ask("stl.stl2rtl", phi, dt);
                cora::Json theirs = cora::Json::object();
                theirs.set("clauses", r.get<cora::Json>("clauses"))
                    .set("psi", r.get<cora::Json>("psi"));
                test::check(!refused, "stl2rtl: CORA.cpp refuses what the oracle converts");
                if (!refused) {
                    aux_same("stl2rtl", mine, theirs);
                }
            } catch (const std::exception &) {
                test::check(refused, "stl2rtl: the oracle refuses what CORA.cpp converts");
            }
        }
    });
    return test::finish("test_lean_spec_sampled");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
