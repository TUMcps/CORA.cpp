// priv_check_domain - the domain check of the elementary functions of Taylm
//
// The check that an elementary function of a Taylor model is defined, shared by the functions of
// Taylm.
//
// See also: priv_check_domain.cpp

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"

#include <string>

namespace cora::sets {

/// Raises Error::out_of_domain unless the hull of the constant term and the range of T lies in the
/// open interval (lo, hi), which `domain` names in the message.
void priv_check_domain(const Taylm &T, double lo, double hi, const std::string &domain);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
