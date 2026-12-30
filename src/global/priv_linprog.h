// priv_linprog - the solver and the check behind linprog, and a test hook on the solver's answers
//
// The solver only suggests: linprog checks its answer. The property tests replace the answers by
// wrong ones and require a sound result or an error.
//
// Syntax:
//           std::vector<LinProgResult> rs = detail::priv_linprog_simplex(lp, costs)
//           detail::priv_linprog_certify(lp, directions, G, c, rs)
//           detail::priv_linprog_trust(r, offset)
//           double v = detail::priv_round_down(q)
//           detail::priv_tamper_linprog(tamper)
//           detail::priv_tamper_linprog({})
//
// Inputs:
//           lp - the program
//           costs - the costs to minimize over its constraints
//           directions - per answer its cost, or with G the direction d
//           G - null, or the matrix of d'(c + G x)
//           c - null, or its offset vector
//           r - one answer
//           offset - what is added to its value
//           q - a rational number
//           tamper - a change of every answer of the solver; none: the answers as solved
//
// Outputs:
//           rs - one answer per cost
//           v - a double at most q
//
// See also: linprog

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA has no such tests

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/linprog.h"
#include "global/exact_rational.h"

#include <functional>
#include <vector>

namespace cora::detail {

/// The solver: per cost its status, point, value and multipliers over the constraints of lp.
std::vector<LinProgResult> priv_linprog_simplex(const LinProg &lp,
                                                const std::vector<std::vector<double>> &costs);

/// The solver of one's own in force on this thread, null for the built-in one.
const LinProgSolver *priv_linprog_solver();

/// The answers of a solver of one's own to the costs, with the values of their points. An answer
/// whose point misses a row or bound claims nothing; one of the wrong size raises
/// Error::wrong_value.
std::vector<LinProgResult> priv_linprog_foreign(const LinProgSolver &solver, const LinProg &lp,
                                                const std::vector<std::vector<double>> &costs);

/// Whether the exact check confirms a checked answer: a bound at its value, or emptiness.
bool priv_linprog_confirmed(const LinProgResult &r);

/// Sets lower, upper, feasible and empty of the answers where an exact check proves them.
void priv_linprog_certify(const LinProg &lp, const std::vector<std::vector<double>> &directions,
                          const std::vector<double> *G, const std::vector<double> *c,
                          std::vector<LinProgResult> &rs);

/// The solver's answer taken as it is, unchecked, its value moved by offset.
void priv_linprog_trust(LinProgResult &r, double offset);

/// A double at most q, q itself if it is one; -Inf where none is in range.
double priv_round_down(const ExactRational &q);

/// Sets the change of every answer of the solver, for all threads; not while programs run.
void priv_tamper_linprog(std::function<void(const LinProg &, LinProgResult &)> tamper);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
