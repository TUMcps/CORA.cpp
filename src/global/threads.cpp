// threads - the thread pool's width and the bar a parallel region must clear
//
// Syntax:
//           configure_threads();
//           int nt = threads_for(iterations, work);
//           set_num_threads(4);
//           EigenThreads narrow(work);
//
// Inputs:
//           iterations - the loop length
//           work - about how many scalar operations its body costs
//
// Outputs:
//           nt - the threads to use: the whole pool, or 1
//
// See also: threads.h

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the thread pool has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/threads.h"
#include "global/tensor/derived.h"

#include <Eigen/Core>
#include <system_error>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Scalar operations a thread needs before it pays for being gathered into a region.
/// Since a region takes either one thread or the whole pool, the bar it has to clear is
/// this times the pool: below that, the barrier costs more than the work it divides.
constexpr long long kMinWorkPerThread = 1 << 12;

/// The same for a product Eigen splits itself, where the bar is far higher: gathering a
/// thread into a GEMM costs on the order of 100 us on a two-socket machine, so a thread
/// needs about a millisecond of arithmetic before it pays for itself.
constexpr long long kMinWorkPerEigenThread = 1 << 22;

std::atomic<int> configured{0};

/// The physical cores, counted from the kernel's topology: sibling hyperthreads share a
/// `thread_siblings_list`, so the distinct lists are the cores. Falls back to everything
/// the runtime reports when the topology is not readable.
int aux_physical_cores() {
    namespace fs = std::filesystem;
    std::set<std::string> cores;
    std::error_code ec;
    for (const auto &entry : fs::directory_iterator("/sys/devices/system/cpu", ec)) {
        const fs::path list = entry.path() / "topology" / "thread_siblings_list";
        std::ifstream file(list);
        std::string siblings;
        if (file && std::getline(file, siblings)) {
            cores.insert(siblings);
        }
    }
    if (!cores.empty()) {
        return static_cast<int>(cores.size());
    }
    const unsigned reported = std::thread::hardware_concurrency();
    return reported > 0 ? static_cast<int>(reported) : 1;
}

/// The whole text of a file, "" when it cannot be read.
std::string aux_read(const char *path) {
    std::ifstream file(path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

/// The CPUs this process may run on; 0 where the system cannot say.
int aux_affinity() {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        return CPU_COUNT(&set);
    }
#endif
    return 0;
}

/// The default width: the cgroup quota (v2, else v1), the affinity mask and the physical cores.
int aux_default_threads() {
    int n = aux_physical_cores();
    const int quota = quota_cpus(aux_read("/sys/fs/cgroup/cpu.max"),
                                 aux_read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
                                 aux_read("/sys/fs/cgroup/cpu/cpu.cfs_period_us"));
    if (quota > 0) {
        n = std::min(n, quota);
    }
    const int affinity = aux_affinity();
    if (affinity > 0) {
        n = std::min(n, affinity);
    }
    return std::max(1, n);
}

/// The threads asked for by the environment, 0 if neither variable holds a count.
/// CORACPP_NUM_THREADS comes before OMP_NUM_THREADS (whose first list entry counts).
int aux_requested() {
    for (const char *name : {"CORACPP_NUM_THREADS", "OMP_NUM_THREADS"}) {
        const char *value = std::getenv(name);
        const int n = value != nullptr ? std::atoi(value) : 0;
        if (n > 0) {
            return n;
        }
    }
    return 0;
}

/// Sets every pool to `n`.
void aux_apply(int n) {
#ifdef _OPENMP
    omp_set_num_threads(n);
#endif
    Eigen::setNbThreads(n);
    detail::set_backend_threads(n);
}

/// The pools of every operation at one thread for a scope, then the width of before.
class OneThreadEach {
  public:
    OneThreadEach() : previous_(max_threads()) { set_num_threads(1); }
    ~OneThreadEach() { set_num_threads(previous_); }
    OneThreadEach(const OneThreadEach &) = delete;
    OneThreadEach &operator=(const OneThreadEach &) = delete;

  private:
    int previous_;
};

/// Runs f(0), ..., f(n - 1) on a thread each and returns what each threw (null: nothing); the
/// threads are joined when their vector leaves the scope, also if one cannot start.
std::vector<std::exception_ptr> aux_run(std::size_t n, const std::function<void(std::size_t)> &f) {
    std::vector<std::exception_ptr> failures(n);
    {
        std::vector<std::jthread> pool;
        pool.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            pool.emplace_back([&failures, &f, i] {
                try {
                    f(i);
                } catch (...) {
                    failures[i] = std::current_exception();
                }
            });
        }
    }
    return failures;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Thread count ------------------------------------------------------------------------------------

// The CPUs of a quota: ceil(quota / period), from whichever cgroup version has the text.
int quota_cpus(const std::string &cpu_max, const std::string &cfs_quota,
               const std::string &cfs_period) {
    // 1. the quota and its period
    double quota = 0, period = 0;
    // 2. from cgroup v2 or v1
    if (!cpu_max.empty()) {
        std::istringstream(cpu_max) >> quota >> period; // "max <period>" fails to read: no quota
    } else {
        std::istringstream(cfs_quota) >> quota; // -1: no quota
        std::istringstream(cfs_period) >> period;
    }
    // 3. no quota is no limit
    if (quota <= 0 || period <= 0) {
        return 0;
    }
    // 4. whole CPUs, rounded up
    return std::max(1, static_cast<int>(std::ceil(quota / period)));
}

// Quota, affinity and cores: the least.
int available_threads() {
    // 1. the default count
    return aux_default_threads();
}

// The pools, once: the environment's count, else the default.
void configure_threads() {
    // 1. configured once
    if (configured != 0) {
        return;
    }
    // 2. the environment's count, if any
    const int requested = aux_requested();
    // 3. the environment's count, else the default
    const int n = requested > 0 ? requested : aux_default_threads();
    // 4. the count in force
    configured = n;
    // 5. the pools take it
    aux_apply(n);
}

// The pools to n, or to the configured default for n < 1.
void set_num_threads(int n) {
    // 1. the environment's count, if any
    const int requested = aux_requested();
    // 2. a count below one asks for the environment's or the default
    n = n >= 1 ? n : (requested > 0 ? requested : aux_default_threads());
    // 3. the count in force
    configured = n;
    // 4. the pools take it
    aux_apply(n);
}

// The width the pools were set to.
int max_threads() {
    // 1. the pools are configured
    configure_threads();
    // 2. the count in force
    return configured;
}


// Threads of one's own ----------------------------------------------------------------------------

// An exception that leaves a thread ends the program: each is caught and rethrown by the caller.
void run_threads(std::size_t n, const std::function<void(std::size_t)> &f) {
    // 1. the threads are the parallelism: the pools inside an operation stay at one thread
    const OneThreadEach narrow;
    // 2. one thread per call, each failure kept
    const std::vector<std::exception_ptr> failures = aux_run(n, f);
    // 3. the first failure, to the caller
    for (const std::exception_ptr &failure : failures) {
        if (failure) {
            std::rethrow_exception(failure);
        }
    }
}


// Regions -----------------------------------------------------------------------------------------

// Eigen -------------------------------------------------------------------------------------------

// A product gets as many threads as its work can keep busy, at most the pool.
EigenThreads::EigenThreads(long long work) : previous_(Eigen::nbThreads()) {
    // 1. one thread per share of the work
    const long long by_work = std::max<long long>(1, work / kMinWorkPerEigenThread);
    // 2. never more than the pool has
    Eigen::setNbThreads(static_cast<int>(std::min<long long>(by_work, max_threads())));
}

// Back to the pool on the way out.
EigenThreads::~EigenThreads() {
    // 1. the count before the scope
    Eigen::setNbThreads(previous_);
}

// The whole pool once the work clears the bar, else one thread: never a team in between.
int threads_for(long long iterations, long long work) {
    // 1. one iteration or little work needs no pool
    if (iterations <= 1 || work < kMinWorkPerThread) {
        return 1; // no pool needed, none configured
    }
    // 2. the whole pool once the work clears the bar, else one thread
    return work >= kMinWorkPerThread * max_threads() ? max_threads() : 1;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
