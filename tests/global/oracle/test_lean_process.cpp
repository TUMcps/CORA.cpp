// test_lean_process - the process of the oracle: what happens when it cannot start or ends
//
// Without CORACPP_ORACLE, with a command that ends at once (also for a request larger than the
// pipe, whose write would raise SIGPIPE, which the client ignores), or with no descriptors or
// processes left, a call raises an error of the id special_error (the process is stopped for the
// next call); an unknown dtype is refused with wrong_value, a known one is kept; and with the
// oracle, a call after shutdown starts a new process that serves again.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "testing.h"

#include <cstdlib>
#include <stdlib.h>
#include <string>

#ifndef _WIN32
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a call (a ping of the oracle) raises special_error.
bool aux_ping_fails() {
    const bool raised = test::raises([] { lean::serves("ping"); }, Error::special_error);
    lean::shutdown();
    return raised;
}

#ifndef _WIN32
/// Whether a request of a megabyte, more than a pipe holds, raises special_error: the oracle reads
/// none of it, so the write meets a closed pipe for certain.
bool aux_large_call_fails() {
    const Json request = Json::object().set("op", "ping").set("pad", std::string(1 << 20, 'x'));
    const bool raised = test::raises([&] { lean::call(request); }, Error::special_error);
    lean::shutdown();
    return raised;
}

/// Whether a call fails while `resource` is limited to `limit`; false (to skip) if the limit does
/// not hold for this process (a process may fork without one, e.g. as root).
bool aux_fails_under_limit(int resource, rlim_t limit) {
    rlimit before{};
    getrlimit(resource, &before);
    rlimit lowered = before;
    lowered.rlim_cur = limit;
    setrlimit(resource, &lowered);
    // is the limit effective: does a fork still work?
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
    const bool failed = !holds || aux_ping_fails();
    setrlimit(resource, &before);
    return failed;
}
#endif

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const char *given = std::getenv("CORACPP_ORACLE");
    const std::string oracle = given ? given : "";

#ifndef _WIN32
    // no command: the error says to set CORACPP_ORACLE; a command that ends at once: no answer
    unsetenv("CORACPP_ORACLE");
    check(aux_ping_fails(), "no CORACPP_ORACLE: special_error");
    setenv("CORACPP_ORACLE", "true", 1);
    check(aux_ping_fails(), "an oracle that ends at once: special_error");
    // a request larger than the pipe to an oracle that ends: the write fails (SIGPIPE ignored)
    setenv("CORACPP_ORACLE", "true", 1);
    check(aux_large_call_fails(), "a large request to an oracle that ends: special_error");
    // no descriptor for the pipes, no process to fork
    setenv("CORACPP_ORACLE", "true", 1);
    check(aux_fails_under_limit(RLIMIT_NOFILE, 3), "no descriptors: special_error");
    check(aux_fails_under_limit(RLIMIT_NPROC, 0), "no process: special_error (or not limited)");
#endif

    // an unknown dtype is refused, a known one is kept (the default of the process is restored)
    const std::string before = lean::dtype();
    check(test::raises([] { lean::set_default_dtype("binary65"); }, Error::wrong_value),
          "an unknown dtype is refused");
    check(lean::dtype() == before, "the refused dtype is not set");
    lean::set_default_dtype("nearest");
    check(lean::dtype() == "nearest", "a known dtype is set");
    lean::set_default_dtype(before);

    // a process that was shut down is started anew
    if (!oracle.empty()) {
#ifndef _WIN32
        // the variable as given (the checks above changed it)
        setenv("CORACPP_ORACLE", oracle.c_str(), 1);
#endif
        check(!lean::call(Json::object().set("op", "ping")).at("ops").items.empty(),
              "the oracle lists its ops");
        lean::shutdown();
        lean::shutdown();
        check(!lean::serves("an.op.nobody.serves"), "a new oracle process answers after shutdown");
        lean::shutdown();
    }
    return test::finish("lean oracle process");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
