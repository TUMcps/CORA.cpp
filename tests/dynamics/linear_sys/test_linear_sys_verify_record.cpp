// test_linear_sys_verify_record - the whole record of reachavoid:zonotope, pinned
//
// CORALean replays the grids and witnesses of a run, so what chooses them (the first error bound,
// the distances of the inner and outer sets to the specification and the refinement by them) shows
// in the verdict alone, and an error there costs steps or a verdict. Here the record of runs that
// take several passes is held: the steps, budgets and witnesses of every pass, the statistics and
// the counterexample. These are REGRESSION VALUES, taken from the code itself on 25-December-2026;
// a change of the search changes them, and they are then to be taken anew. What has a meaning of
// its own is test_linear_sys_verify_margins.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA keeps no record of the passes

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// The halfspaces a y <= b of a safe or unsafe set.
struct Part {
    bool safe;
    std::vector<Vec> a;
    Vec b;
};

struct Case {
    std::string name;
    std::vector<Part> sets;
    Vec c, G;      ///< the initial set of two states, its generators one per row
    double uc, gu; ///< the input's center and generator
    double t_final;
};

/// A damped rotation with one input on the second state.
VerifyResult aux_run(const Case &k, VerifyZonotopeTrace &trace) {
    const LinearSys sys(Tensor({{-0.3, 2.0}, {-2.0, -0.3}}), Tensor({{0.5}, {1.0}}),
                        Tensor({{1.0, 0.0}, {0.5, 1.0}}));
    const Zonotope R0(Tensor::from_data(k.c, {2}),
                      Tensor::from_data(k.G, {int64_t(k.G.size()) / 2, 2}));
    const Zonotope U(Tensor::from_data({k.uc}, {1}), Tensor::from_data({k.gu}, {1, 1}));
    std::vector<Specification> specs;
    for (const Part &s : k.sets) {
        Vec flat;
        for (const Vec &row : s.a) {
            flat.insert(flat.end(), row.begin(), row.end());
        }
        const auto rows = int64_t(s.a.size());
        const Polytope P(Tensor::from_data(flat, {rows, 2}), Tensor::from_data(s.b, {rows}));
        specs.push_back(s.safe ? Specification::safe_set(P) : Specification::unsafe_set(P));
    }
    return priv_verify_ra_zonotope(sys, R0, U, k.t_final, specs, &trace);
}

/// The record as numbers: the statistics, the counterexample, then of every pass its steps, the
/// full ones, the sums of the step sizes weighted by the place and of the budgets, and of every
/// witness its specification, time and coefficients.
Vec aux_record(const VerifyResult &r, const VerifyZonotopeTrace &trace) {
    Vec out{double(r.verified), double(r.iterations), double(r.num_steps), r.time_step};
    if (r.falsification) {
        out.push_back(r.falsification->time);
        const Vec x0 = r.falsification->x0.data();
        out.insert(out.end(), x0.begin(), x0.end());
    }
    // the passes, then the witnesses
    for (const std::vector<VerifyGridStep> &grid : trace.passes) {
        double full = 0, place = 0, budget = 0;
        for (std::size_t j = 0; j < grid.size(); ++j) {
            full += grid[j].full;
            place += double(j + 1) * grid[j].dt;
            budget += grid[j].budget;
        }
        out.insert(out.end(), {double(grid.size()), full, place, budget});
    }
    // every witness tried, in order
    for (const VerifyZonoWitness &w : trace.witnesses) {
        out.insert(out.end(), {double(w.spec), w.t});
        out.insert(out.end(), w.b.begin(), w.b.end());
        // the coefficients of the input
        out.insert(out.end(), w.beta.begin(), w.beta.end());
    }
    return out;
}

/// Runs of one, two and four passes, verified, falsified and with unsafe boxes.
std::vector<Case> aux_cases() {
    const Vec c{1.0, 0.0}, box{0.1, 0.0, 0.0, 0.1}, skew{0.2, 0.05, -0.05, 0.1}, zero{0.0, 0.0},
        none{0.0, 0.0};
    const auto safe = [](double a1, double a2, double b) {
        return Part{true, {{a1, a2}}, {b}};
    };
    const auto unsafe = [](double x0, double x1, double y0, double y1) {
        return Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0, 1}}, {-x0, x1, -y0, y1}};
    };
    return {
        {"input, four passes", {safe(1.0, 0.0, 0.9)}, zero, none, 0.5, 0.5, 2.0},
        {"input, violated after two", {safe(1.0, 0.0, 0.7)}, zero, none, 0.5, 0.5, 2.0},
        {"input, above", {safe(1.0, 0.0, 0.8)}, zero, none, 0.5, 0.5, 2.0},
        {"both, two passes", {safe(1.0, 0.0, 1.2)}, c, box, 0.5, 0.5, 2.0},
        {"safe, violated", {safe(-1.0, 0.0, 0.55)}, c, box, 0.2, 0.1, 2.0},
        {"box grazed", {unsafe(0.0, 0.5, -1.05, -0.9)}, c, skew, 0.0, 0.05, 2.0},
        {"corner", {Part{false, {{-1, -1}, {-1, 1}}, {-1.25, -0.2}}}, c, box, 0.2, 0.1, 2.0},
        {"two safe and a box",
         {safe(1.0, 0.0, 1.2), safe(0.0, -1.0, 2.0), unsafe(-0.7, -0.62, 0.0, 0.3)},
         c, box, 0.2, 0.1, 2.0},
        {"no input", {safe(0.0, 1.0, 0.80)}, c, skew, 0.0, 1e-9, 3.0},
    };
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. the record of every case against its pinned values
    const std::vector<std::vector<double>> expected{
        {1, 4, 1947, 0.00048828125, 12, 12, 14, 0.15, 41, 17, 46.65625, 0.0379206866027, 201, 69,
         219.85546875, 0.00749645704749, 1947, 214, 2122.68505859, 0.000749645704749},
        {0, 2, 52, 0.015625, 0.9375, 0, 0, 15, 15, 18.1875, 0.116666666667, 52, 29, 57.828125,
         0.0303303990915, 0, 0.9375, 1, 1},
        {0, 4, 373, 0.00390625, 1.015625, 0, 0, 13, 13, 15.375, 0.133333333333, 21, 10, 24.4375,
         0.0784686692046, 41, 20, 46.71875, 0.037627214233, 373, 173, 409.85546875,
         0.0040153248332, 0, 1.015625, 1, 1},
        {1, 2, 92, 0.015625, 11, 11, 13.375, 0.166666666667, 92, 7, 101.71875, 0.0166666666667},
        {0, 1, 668, 0.001953125, 1.2421875, 1.1, -0.1, 668, 668, 645.91796875, 0.000515469551165,
         0, 1.2421875, 1, -1, -1},
        {0, 1, 72, 0.015625, 0.6875, 1.25, -0.05, 72, 72, 66, 0.00428002650308, 0, 0.6875, 1, -1,
         -1},
        {0, 1, 167, 0.0078125, 0.0078125, 1.1, -0.00937505907186, 167, 167, 162.0078125,
         0.00208843698259, 0, 0.0078125, 1, -0.0937505907186, 1},
        {1, 1, 43, 0.03125, 43, 43, 42.46875, 0.00858876182504},
        {1, 1, 11, 0.1875, 11, 11, 20.4375, 0.0589428945103},
    };
    // 2. run every case and compare
    const std::vector<Case> cases = aux_cases();
    for (std::size_t k = 0; k < cases.size(); ++k) {
        VerifyZonotopeTrace trace;
        const VerifyResult r = aux_run(cases[k], trace);
        const Vec got = aux_record(r, trace);
        check(k < expected.size() && got.size() == expected[k].size(),
              cases[k].name + ": the record's size " + std::to_string(got.size()));
        bool same = k < expected.size() && got.size() == expected[k].size();
        for (std::size_t i = 0; same && i < got.size(); ++i) {
            same = std::abs(got[i] - expected[k][i]) <= 1e-6 * (1.0 + std::abs(expected[k][i]));
            check(same, cases[k].name + ": value " + std::to_string(i));
        }
        // the record itself, to take the values anew after a change of the search
        for (std::size_t i = 0; !same && i < got.size(); ++i) {
            std::fprintf(stderr, "%.12g%s", got[i], i + 1 < got.size() ? ", " : "\n");
        }
    }
    return test::finish("linearSys verify record");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
