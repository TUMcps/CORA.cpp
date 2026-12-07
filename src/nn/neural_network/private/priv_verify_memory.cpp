// priv_verify_memory - out of memory in verify: its detection and the tests' injection
//
// priv_is_oom tells an out-of-memory error from any other by its type or message (std's
// bad_alloc, CORA.cpp's Error::out_of_memory, torch's message); verify then backs off or leaves
// the verdict open. priv_oom_site marks a point where the verifier allocates; priv_inject_oom
// arms it for a test, so that the calls after the next `skip` throw `count` times.
//
// Syntax:
//           if (priv_is_oom(error)) ...;   priv_oom_site("zonotack_batch");
//
// See also: priv_verify.h, verify.cpp, priv_verify_zonotack.cpp

// Authors:       Claude Opus 5.5
// Written:       03-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the C++ exceptions of out of memory and their injection (CORA: MATLAB's errors)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "nn/neural_network/private/priv_verify.h"

#include <atomic>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <utility>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The tests' out of memory ------------------------------------------------------------------------

/// The armed sites (priv_inject_oom): per site the calls to skip and the calls that throw.
std::map<std::string, std::pair<int64_t, int64_t>> &aux_oom_sites() {
    static std::map<std::string, std::pair<int64_t, int64_t>> sites;
    return sites;
}
std::mutex &aux_oom_mutex() {
    static std::mutex mutex;
    return mutex;
}
/// How many sites are armed: priv_oom_site's one load while none is.
std::atomic<int64_t> &aux_oom_armed() {
    static std::atomic<int64_t> armed(0);
    return armed;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Out of memory -----------------------------------------------------------------------------------

bool priv_is_oom(const std::exception &error) {
    // std's, CORA's and torch's (by its message)
    const auto *cora_error = dynamic_cast<const Error *>(&error);
    if (cora_error && cora_error->id() == Error::out_of_memory) {
        return true;
    }
    const std::string what = error.what();
    return dynamic_cast<const std::bad_alloc *>(&error) != nullptr ||
           what.find("out of memory") != std::string::npos ||
           what.find("can't allocate memory") != std::string::npos ||
           what.find("CORA:outOfMemory") != std::string::npos;
}

// The tests' out of memory ------------------------------------------------------------------------

void priv_oom_site(const char *site) {
    // nothing armed: one load
    if (aux_oom_armed().load(std::memory_order_relaxed) == 0) {
        return;
    }
    const std::lock_guard<std::mutex> lock(aux_oom_mutex());
    auto it = aux_oom_sites().find(site);
    if (it == aux_oom_sites().end()) {
        return;
    }
    // the calls to skip first, then the ones that throw
    auto &[skip, count] = it->second;
    if (skip > 0) {
        --skip;
        return;
    }
    if (--count == 0) {
        aux_oom_sites().erase(it);
        aux_oom_armed().fetch_sub(1, std::memory_order_relaxed);
    }
    CORA_FAIL(Error::out_of_memory, std::string("out of memory (injected at ") + site + ")");
}

void priv_inject_oom(const std::string &site, int64_t skip, int64_t count) {
    // the site's old arming replaced (count 0: only removed)
    const std::lock_guard<std::mutex> lock(aux_oom_mutex());
    auto &sites = aux_oom_sites();
    const bool had = sites.erase(site) > 0;
    if (had) {
        aux_oom_armed().fetch_sub(1, std::memory_order_relaxed);
    }
    if (count <= 0) {
        return;
    }
    sites[site] = {skip, count};
    aux_oom_armed().fetch_add(1, std::memory_order_relaxed);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
