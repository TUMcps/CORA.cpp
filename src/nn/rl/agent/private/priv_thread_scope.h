// priv_thread_scope - a helper of the functions of Agent that several files share
//
// See also: update.cpp, train.cpp

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <ATen/Parallel.h>

namespace cora::nn::rl {

/// The intra-op threads of the CPU while an update or a loop runs: the tensors are small, so the
/// thread pool costs more than it gains (0 leaves torch's own setting).
class ThreadScope {
  public:
    explicit ThreadScope(int threads) : before_(at::get_num_threads()) {
        if (threads > 0 && threads != before_) {
            at::set_num_threads(threads);
        }
    }
    ~ThreadScope() { at::set_num_threads(before_); }
    ThreadScope(const ThreadScope &) = delete;
    ThreadScope &operator=(const ThreadScope &) = delete;

  private:
    int before_;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
