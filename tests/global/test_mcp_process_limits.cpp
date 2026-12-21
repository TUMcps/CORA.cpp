// test_mcp_process_limits - a program that the MCP tools run, under the limits of the system
//
// A process that cannot be started (no descriptors for its pipes, no process left to fork) is
// refused with special_error, and the same call without the limit runs the program and returns its
// output and its exit code.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the MCP server of this library has no counterpart in CORA.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "global/mcp/private/priv.h"
#include "testing.h"

#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace cora;
using namespace cora::mcp;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

#ifndef _WIN32
/// Whether the run of /bin/echo raises special_error while `resource` is limited to `limit`; a
/// limit that the process does not obey (root may fork without one) counts as raised.
bool aux_refused_under_limit(int resource, rlim_t limit) {
    rlimit before{};
    getrlimit(resource, &before);
    rlimit lowered = before;
    lowered.rlim_cur = limit;
    setrlimit(resource, &lowered);
    // a fork that still works says the limit does not hold
    bool holds = true;
    if (resource == RLIMIT_NPROC) {
        const pid_t pid = fork();
        if (pid == 0) {
            _exit(0);
        }
        if (pid > 0) {
            waitpid(pid, nullptr, 0);
            holds = false;
        }
    }
    const bool refused =
        !holds || test::raises([] { (void)priv_run_process({"/bin/echo", "x"}, {}, 5.0, 0); },
                               Error::special_error);
    setrlimit(resource, &before);
    return refused;
}
#endif

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
#ifndef _WIN32
    // the program without a limit: its output and exit code
    const ProcessResult ok = priv_run_process({"/bin/echo", "hello"}, {}, 5.0, 0);
    check(ok.out == "hello\n" && ok.exit_code == 0 && !ok.timed_out, "the output of a program");
    const ProcessResult sh =
        priv_run_process({"/bin/sh", "-c", "echo $X; exit 3"}, {"X=y"}, 5.0, 0);
    check(sh.out == "y\n" && sh.exit_code == 3, "the environment and the exit code");
    // the limits of the system
    check(aux_refused_under_limit(RLIMIT_NOFILE, 3), "no descriptor for the pipes");
    check(aux_refused_under_limit(RLIMIT_NPROC, 0), "no process to fork");
#endif
    return test::finish("mcp process limits");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
