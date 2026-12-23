// test_threads - the thread count (quota parser, default, set_num_threads) and run_threads

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA.cpp only: the policy of the repository

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/threads.h"
#include "testing.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void quota_parser() {
    check(quota_cpus("1600000 100000\n", "", "") == 16, "v2: quota over period");
    check(quota_cpus("150000 100000", "", "") == 2, "v2: a fraction rounds up");
    check(quota_cpus("50000 100000", "", "") == 1, "v2: at least one CPU");
    check(quota_cpus("max 100000\n", "", "") == 0, "v2: max is no quota");
    check(quota_cpus("max", "", "") == 0, "v2: no period");
    check(quota_cpus("", "1600000\n", "100000\n") == 16, "v1: quota over period");
    check(quota_cpus("", "-1\n", "100000\n") == 0, "v1: -1 is no quota");
    check(quota_cpus("", "200000", "") == 0, "v1: no period");
    check(quota_cpus("", "", "") == 0, "nothing readable is no quota");
    check(quota_cpus("garbage 100000", "", "") == 0, "unreadable is no quota");
}

void setting() {
    check(available_threads() >= 1, "at least one thread is available");
    set_num_threads(3);
    check(max_threads() == 3, "set_num_threads sets the pools");
    check(threads_for(1000, 1LL << 40) == 3, "... and the width of a region");
    set_num_threads(0);
    // 0 goes back to the default
    check(max_threads() >= 1, "0 goes back to the default");
}

/// Every call of run_threads runs; the exception of the least index reaches the caller.
void threads_of_ones_own() {
    set_num_threads(3);
    std::vector<int> ran(8, 0);
    run_threads(ran.size(), [&](std::size_t i) { ran[i] = max_threads(); });
    check(ran == std::vector<int>(8, 1), "every call runs, its operations on one thread");
    check(max_threads() == 3, "the width of before is back");
    std::string caught;
    try {
        run_threads(ran.size(), [&](std::size_t i) {
            ran[i] = 2;
            if (i == 5 || i == 2) {
                throw std::runtime_error("call " + std::to_string(i));
            }
        });
    } catch (const std::runtime_error &e) {
        caught = e.what();
    }
    check(caught == "call 2", "the failure of the least index is rethrown");
    check(ran == std::vector<int>(8, 2), "... after every call ran");
    check(max_threads() == 3, "... with the width of before");
    run_threads(0, [](std::size_t) {});
    set_num_threads(0);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    quota_parser();
    setting();
    threads_of_ones_own();
    return test::finish("threads");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
