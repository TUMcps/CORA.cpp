// json - just enough JSON for the catalog's `params`
//
// Every instance is a flat object of strings and numbers, so a scanner for one key at a
// time is all this needs — and it keeps the tool to Eigen and GLPK.

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <optional>
#include <string>

namespace cora::comp {

/// The string value of `key`, or nothing if it is absent or not a string.
std::optional<std::string> json_string(const std::string &doc, const std::string &key);

/// The numeric value of `key`, or nothing if it is absent or not a number.
std::optional<double> json_number(const std::string &doc, const std::string &key);

} // namespace cora::comp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
