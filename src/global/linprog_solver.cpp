// linprog_solver - a solver of linear programs of one's own, for this thread
//
// linprog asks the solver in force on the thread and checks each answer in exact arithmetic; where
// the check does not confirm an answer, the built-in solver answers instead. So a solver of one's
// own changes the speed and, within the tolerance, the point found, but no proof rests on it. While
// it runs, the built-in solver is in force: it may call linprog itself.
//
// Syntax:
//           LinProgSolverScope own(solver);
//           set_linprog_solver(solver);
//
// Inputs:
//           solver - a function (lp, costs) that gives one LinProgResult per cost; empty: the
//             built-in solver
//
// See also: linprog, linprog_check, priv_linprog_foreign

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's solver is MATLAB's linprog or MOSEK

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "global/priv_linprog.h"

#include <utility>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// This thread's solver, null for the built-in one.
thread_local const LinProgSolver *aux_solver = nullptr;

} // namespace


// ===========================================  MAIN  =========================================== //

const LinProgSolver *detail::priv_linprog_solver() { return aux_solver; }

LinProgSolverScope::LinProgSolverScope(LinProgSolver solver)
    : solver_(std::move(solver)), previous_(aux_solver) {
    // 1. the solver of the scope, restored when it ends
    aux_solver = solver_ ? &solver_ : nullptr;
}

LinProgSolverScope::~LinProgSolverScope() { aux_solver = previous_; }

void set_linprog_solver(LinProgSolver solver) {
    // 1. never freed: a function of Python must not be destroyed after the interpreter has ended
    aux_solver = solver ? new LinProgSolver(std::move(solver)) : nullptr;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
