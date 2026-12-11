// method_options - the options of the training methods by name
//
// The variant of the options of every training method (point, set, madry, gowal, trades, sabr),
// with the name of the method of an options value, the options of a method by its name, and the
// check of a value out of its range (Error::wrong_field_value or Error::not_supported).
//
// Syntax:
//           MethodOptions m = method_of("set");
//           std::string name = method_name(m);
//           validate(m);
//
// Options:
//           name - "point", "set", "madry", "gowal", "trades" or "sabr"; another raises
//             wrong_field_value
//
// See also: point_options.h, set_options.h, train_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA selects the method by a string in the options of train

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/madry_options.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/sabr_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/trades_options.h"

#include <string>
#include <variant>

namespace cora::nn {
/// The options of the training methods.
using MethodOptions =
    std::variant<PointOptions, SetOptions, MadryOptions, GowalOptions, TradesOptions, SabrOptions>;

/// The name of the method of the options ("point", "set", ...).
std::string method_name(const MethodOptions &options);
/// The options of a method by its name with the defaults (an error for another name).
MethodOptions method_of(const std::string &name);

/// Raises Error::wrong_field_value or Error::not_supported for a value out of its range.
void validate(const MethodOptions &options);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
