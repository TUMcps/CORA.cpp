// priv_check_order - a helper of the functions of Taylm that several files share
//
// See also: priv_check_order.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"

namespace cora::sets {

void priv_check_order(int max_order, const char *operation);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
