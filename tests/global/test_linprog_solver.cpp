// test_linprog_solver - linear programs with a solver of one's own
//
// Property: on random programs, a solver that is right, wrong, silent or without multipliers gives
//           the proved bounds of the built-in one (within 1e-6), and no bound above the optimum
// Property: a solver in force switches the check on; unchecked calls and "off" do not run it;
//           scopes nest, a new thread has the built-in solver, a solver may call linprog itself
// Property: answers of a wrong size are refused

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's solver is MATLAB's linprog or MOSEK

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace cora;
using test::check;
using Status = LinProgResult::Status;
using Costs = std::vector<std::vector<double>>;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// How often a solver of a test ran.
int calls = 0;

/// The built-in answers, changed by `change`.
LinProgSolver aux_solver(const std::function<void(LinProgResult &)> &change) {
    return [change](const LinProg &lp, const Costs &costs) {
        ++calls;
        // linprog inside a solver: the built-in one, no recursion
        std::vector<LinProgResult> rs = linprog(lp, costs, false);
        for (LinProgResult &r : rs) {
            r.fval = r.lower = 1e6; // not read
            change(r);
        }
        return rs;
    };
}

/// A program over the box [-1, 1]^2 cut by a random halfspace, empty for some of them.
LinProg aux_program(Rng &rng) {
    LinProg lp;
    lp.n = 2;
    lp.f = {rng.uniform(-1, 1), rng.uniform(-1, 1)};
    lp.Aineq = {rng.uniform(-1, 1), rng.uniform(-1, 1)};
    lp.bineq = {rng.uniform(-2.5, 1)};
    lp.lb = {-1, -1};
    lp.ub = {1, 1};
    return lp;
}

/// Every solver gives the bounds of the built-in one.
void bounds() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::pair<std::string, LinProgSolver>> solvers = {
        {"right", aux_solver([](LinProgResult &) {})},
        {"infeasible", aux_solver([](LinProgResult &r) { r.status = Status::infeasible; })},
        {"unbounded", aux_solver([](LinProgResult &r) { r.status = Status::unbounded; })},
        {"another point", aux_solver([](LinProgResult &r) {
             r.x.assign(2, 0.5);
             r.status = Status::optimal;
         })},
        {"NaN", aux_solver([nan](LinProgResult &r) {
             r.x.assign(2, nan);
             r.status = Status::optimal;
         })},
        {"wrong multipliers", aux_solver([](LinProgResult &r) { r.dual_ineq.assign(1, 7.0); })},
        {"NaN multipliers", aux_solver([nan](LinProgResult &r) { r.dual_ineq.assign(1, nan); })},
        {"no multipliers", aux_solver([](LinProgResult &r) { r.dual_ineq.clear(); })}};
    // the bounds of random programs, some of them empty
    Rng rng(7);
    int empty = 0;
    for (int k = 0; k < 40; ++k) {
        const LinProg lp = aux_program(rng);
        const LinProgResult want = linprog(lp, true);
        empty += want.empty ? 1 : 0;
        for (const auto &[name, solver] : solvers) {
            const LinProgSolverScope own(solver);
            const LinProgResult r = linprog(lp);
            check(r.status == want.status && r.empty == want.empty, name + ": the status");
            check(want.empty ||
                      (std::abs(r.lower - want.lower) <= 1e-6 &&
                       std::abs(r.fval - want.fval) <= 1e-6 && r.lower <= want.fval + 1e-12),
                  name + ": the proved bound");
        }
    }
    check(empty > 0 && empty < 40, "some of the programs are empty");
}

/// When the solver runs.
void in_force() {
    Rng rng(3);
    const LinProg lp = aux_program(rng);
    calls = 0;
    {
        const LinProgSolverScope own(aux_solver([](LinProgResult &) {}));
        check(linprog_checked(), "a solver of one's own switches the check on");
        linprog(lp);
        check(calls == 1, "it runs");
        // never unchecked
        linprog(lp, false);
        const LinProgCheckScope off("off");
        linprog(lp);
        check(calls == 1 && !linprog_checked(), "an unchecked call keeps the built-in solver");
    }
    {
        const LinProgSolverScope own(aux_solver([](LinProgResult &) {}));
        const LinProgSolverScope inner(nullptr);
        linprog(lp, true);
        check(calls == 1, "an empty solver is the built-in one");
    }
    // the whole thread, and no other
    set_linprog_solver(aux_solver([](LinProgResult &) {}));
    std::thread([&lp] { linprog(lp, true); }).join();
    check(calls == 1, "a new thread has the built-in solver");
    linprog(lp);
    set_linprog_solver(nullptr);
    linprog(lp, true);
    check(calls == 2, "set and set back");
}

/// The operations of sets use it.
void sets_use_it() {
    const sets::Polytope P(Tensor({{1.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}), Tensor({1.0, 0.0, 0.0}));
    calls = 0;
    const LinProgSolverScope own(
        aux_solver([](LinProgResult &r) { r.status = Status::infeasible; }));
    const double upper = test::support(P, {1.0, 2.0});
    check(calls > 0 && std::abs(upper - 2.0) <= 1e-9 && upper >= 2.0,
          "a support function with a solver that finds every program empty");
}

/// Answers of a wrong size are refused.
void sizes() {
    Rng rng(3);
    const LinProg lp = aux_program(rng);
    const std::vector<LinProgSolver> solvers = {
        [](const LinProg &, const Costs &) { return std::vector<LinProgResult>(); },
        aux_solver([](LinProgResult &r) {
            r.status = Status::optimal;
            r.x.assign(3, 0.0);
        }),
        aux_solver([](LinProgResult &r) {
            r.status = Status::optimal;
            r.x.assign(2, 0.0);
            r.dual_ineq.assign(2, 0.0);
        })};
    for (const LinProgSolver &solver : solvers) {
        const LinProgSolverScope own(solver);
        check(test::raises([&] { linprog(lp); }, Error::wrong_value, "solver gave"),
              "an answer of a wrong size");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    bounds();
    in_force();
    sets_use_it();
    sizes();
    return test::finish("linprog_solver");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
