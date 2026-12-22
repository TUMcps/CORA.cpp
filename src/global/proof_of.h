// proof_of - which operations are proven: what help, the MCP search and proofs say about a name
//
// The certificates of docs/coverage/certificates.json, compiled into the library (proof_table.def):
// per row of the coverage table the oracle operations it depends on and the CORALean theorems, and
// per operation of the help the rows of its source files and of its built-in algorithms. The status
// of a row is the weakest of its operations, that of an operation of the help the weakest of its
// rows and variants (its algorithms and the values of its arguments `method` and `type`):
// unproven, then conditional, then none, then proven.
//
// Syntax:
//           proof = proof_of(function, full);
//           proof = algorithm_proof(function, name, built_in);
//           line = proof_line(proof);
//           text = proof_definition();
//
// Inputs:
//           function - a name of the help, "LinearSys.reach"
//           full - whether each row lists its oracle operations
//           name - a registered algorithm of the function
//           built_in - whether the library registered it
//           proof - a value of proof_of or algorithm_proof
//
// Outputs:
//           proof - {status, reason, theorems, limits, coralean_commit, rows, variants}
//           line - "Proof: ...", what the text of help says
//           text - what "proven", "conditional", "unproven" and "none" mean
//
// See also: cora/global/help.h, proof_of.cpp, proofs.cpp, scripts/coverage/proof_table.py

// Authors:       Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no proofs.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"

#include <string>

namespace cora::detail {

/// The proof of an operation of the help; `full` adds the oracle operations of each row.
Json proof_of(const std::string &function, bool full);

/// The proof of one algorithm of an operation; "none" for one the library did not register.
Json algorithm_proof(const std::string &function, const std::string &name, bool built_in);

/// The one line of the text of help: the status, the rows proven and the variants.
std::string proof_line(const Json &proof);

/// What the statuses mean, stated once in the overview of help and in the result of proofs.
const std::string &proof_definition();

/// The CORALean commit whose theorems the certificates name.
const std::string &proof_commit();

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
