// priv_format - the name and the version of the file format of an agent
//
// Agent::save writes them, Agent::load refuses a file of another name or version.
//
// See also: save.cpp, load.cpp

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   01-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>

namespace cora::nn::rl {

/// The name and the version of the format: a file of another version is refused.
constexpr const char *kFormat = "cora.rl.agent";

constexpr int64_t kVersion = 1;

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
