// test_lean_online_reach_set_analyzer - CORALean's oracle for the online analyzer
//
// The verdict of the online analyzer of random formulas over box propositions, after each of random
// boxes observed in turn and after a forced propagation: at several propagation frequencies, with
// and without dropping, with time steps whose sums are exact and steps whose sums round. The times
// are compared exactly, as the theorem needs; the random boxes do not touch, where the oracle's
// IsDisjoint may keep one margin.

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/onlineReachSetAnalyzer.m:onlineReachSetAnalyzer
// ORACLE: specification/onlineReachSetAnalyzer.m:observeSet
// ORACLE: specification/onlineReachSetAnalyzer.m:forcePropagation
// ORACLE: specification/onlineReachSetAnalyzer.m:getVerdict

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/analyzer.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A whole number in [0, k).
int aux_pick(oracle::Random &rnd, int k) {
    return std::min(k - 1, static_cast<int>(rnd.uniform(0.0, static_cast<double>(k))));
}

/// The operand `key` holding a wire form.
lean::Operand aux_operand(const char *key, const cora::Json &j) { return {key, lean::Wire(j, "")}; }

/// A random box of dimension n in [-1, 1]^n with sides in [0.1, 1.1].
Interval aux_box(oracle::Random &rnd, int64_t n) {
    std::vector<double> lo, hi;
    for (int64_t i = 0; i < n; ++i) {
        lo.push_back(rnd.uniform(-1.0, 0.5));
        hi.push_back(lo.back() + rnd.uniform(0.1, 1.1));
    }
    return Interval(Tensor::from_data(lo, {n}), Tensor::from_data(hi, {n}));
}

/// Two or three random box propositions over 2 coordinates: both, or one of them; some only in
/// location 1 (0-based).
std::map<std::string, AtomicProposition> aux_aps(oracle::Random &rnd) {
    std::map<std::string, AtomicProposition> aps;
    const int k = 2 + aux_pick(rnd, 2);
    for (int i = 0; i < k; ++i) {
        const int kind = aux_pick(rnd, 3);
        std::vector<int64_t> locs;
        if (aux_pick(rnd, 3) == 0) {
            locs = {1};
        }
        const std::optional<std::vector<int64_t>> dims =
            kind == 2 ? std::nullopt
                      : std::optional<std::vector<int64_t>>(std::vector<int64_t>{kind});
        aps.emplace("p" + std::to_string(i),
                    AtomicProposition(Set(aux_box(rnd, kind == 2 ? 2 : 1)), dims, locs));
    }
    return aps;
}

/// A random formula of the given depth over the propositions aps, its windows in steps of dt: not,
/// and, or, until, finally, globally, release.
Stl aux_online_formula(oracle::Random &rnd, const std::map<std::string, AtomicProposition> &aps,
                       int depth, double dt) {
    // a proposition, or an operator over smaller formulas
    if (depth == 0 || aux_pick(rnd, 4) == 0) {
        auto it = aps.begin();
        std::advance(it, aux_pick(rnd, static_cast<int>(aps.size())));
        return Stl::proposition(it->first, it->second);
    }
    // the first operand and a window in steps
    const Stl a = aux_online_formula(rnd, aps, depth - 1, dt);
    const double lo = dt * aux_pick(rnd, 4);
    const StlInterval I(lo, lo + dt * (1 + aux_pick(rnd, 4)));
    switch (aux_pick(rnd, 7)) {
    case 0:
        return a.not_();
    case 1:
        return a.and_(aux_online_formula(rnd, aps, depth - 1, dt));
    case 2:
        return a.or_(aux_online_formula(rnd, aps, depth - 1, dt));
    case 3:
        return a.until(aux_online_formula(rnd, aps, depth - 1, dt), I);
    case 4:
        return a.finally(I);
    case 5:
        return a.globally(I);
    default:
        return a.release(aux_online_formula(rnd, aps, depth - 1, dt), I);
    }
}

/// The verdict of the online analyzer after each of random boxes, then after the forced
/// propagation.
void aux_online_cases(oracle::Random &rnd) {
    for (int trial = 0; trial < 60; ++trial) {
        const auto aps = aux_aps(rnd);
        // steps of a quarter, whose sums are exact, and of a tenth, whose sums round
        const double dt = trial % 2 == 0 ? 0.25 : 0.1;
        const Stl phi = aux_online_formula(rnd, aps, 3, dt);
        // mostly a propagation after every observation, the case of the theorem
        const int64_t freq = trial % 3 == 0 ? aux_pick(rnd, 3) : 1;
        const bool drop = aux_pick(rnd, 2) == 0;
        OnlineReachSetAnalyzer a(phi, freq, drop);
        // the steps [k dt, (k+1) dt), the last closed, each a box in a random location
        const int K = 1 + aux_pick(rnd, 8);
        cora::Json obs = cora::Json::array();
        for (int k = 0; k < K; ++k) {
            const Interval S = aux_box(rnd, 2);
            const StlInterval I(dt * k, dt * (k + 1), true, k + 1 == K);
            const int64_t loc = aux_pick(rnd, 2);
            a.observe_set(Set(S), I, loc);
            cora::Json o = cora::Json::object();
            o.set("I", lean::stl_json(I)).set("loc", cora::Json(loc + 1));
            obs.push(o.set("set", lean::Interval(S).to_json()));
            // the verdict after the first k + 1 observations, and after the forced propagation
            const auto ask = [&](bool force) {
                const char *op = force ? "onlineReachSetAnalyzer.forcePropagation"
                                       : "onlineReachSetAnalyzer.getVerdict";
                return lean::ask(op, {{"n", lean::Wire(2)},
                                      aux_operand("aps", lean::aps_json(aps)),
                                      aux_operand("phi", lean::online_json(phi.desugar())),
                                      {"propFreq", lean::Wire(freq)},
                                      {"drop", lean::Wire(drop)},
                                      aux_operand("obs", obs),
                                      {"force", lean::Wire(force)}});
            };
            // the same verdict and count, and after the last step the forced propagation
            const lean::Reply r = ask(false);
            test::check(static_cast<int64_t>(a.get_verdict()) ==
                                r.get<cora::Json>("verdict").integer() &&
                            a.num_observations() == r.get<cora::Json>("numObservations").integer(),
                        "online: the oracle's verdict after an observation");
            if (k + 1 == K) {
                a.force_propagation();
                test::check(static_cast<int64_t>(a.get_verdict()) ==
                                ask(true).get<cora::Json>("verdict").integer(),
                            "online: the oracle's verdict after the forced propagation");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("onlineReachSetAnalyzer.getVerdict", aux_online_cases);
    }
    return test::finish("test_lean_online_reach_set_analyzer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
