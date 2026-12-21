// oracle - the dtype of new lean objects and the process that computes them (CORALean)
//
// See also: lean/tensor.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   21-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/oracle.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/settings.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdio.h>
#include <string>
#include <sys/types.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Dtypes ------------------------------------------------------------------------------------------

/// The process default dtype (guarded by its mutex) and this thread's scope (null: the default).
std::mutex default_mutex;
std::string default_dtype = "binary64";
thread_local const std::string *scoped_dtype = nullptr;

/// Whether dtype names a dtype of the oracle.
bool aux_known(const std::string &dtype) {
    const std::string kind = dtype.substr(0, dtype.find(':'));
    const bool has_arg = dtype.find(':') != std::string::npos;
    return dtype == "binary64" || dtype == "float" || dtype == "nearest" ||
           (kind == "ieee" && has_arg) || (kind == "dyadic" && has_arg) ||
           (kind == "fixedpoint" && has_arg);
}

/// The message of an unknown dtype.
std::string aux_unknown(const std::string &dtype) {
    return "unknown dtype '" + dtype +
           "'; use 'binary64', 'ieee:<format>', 'dyadic:<p>', "
           "'fixedpoint:<f>', 'float' or 'nearest'";
}

struct Process {
    bool running = false;
    FILE *in = nullptr;  // the oracle's stdout
    FILE *out = nullptr; // the oracle's stdin
#ifdef _WIN32
    HANDLE handle = nullptr;
#else
    pid_t pid = -1;
#endif
};

// The one oracle process (CORACPP_ORACLE), which serves every dtype.
Process oracle_process;

const char *aux_command() {
    const char *command = std::getenv("CORACPP_ORACLE");
    if (!command || !*command) {
        CORA_FAIL(Error::special_error, "set CORACPP_ORACLE to the command that starts the "
                                        "CORALean oracle, e.g. 'cd CORALean && lake exe oracle'");
    }
    return command;
}

#ifdef _WIN32

// Starts `cmd /c <command>` with its stdin and stdout on two pipes.
void aux_start(Process &oracle) {
    const std::string command = std::string("cmd /s /c \"") + aux_command() + "\"";
    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE child_in, parent_out, parent_in, child_out;
    if (!CreatePipe(&child_in, &parent_out, &inheritable, 0) ||
        !CreatePipe(&parent_in, &child_out, &inheritable, 0)) {
        CORA_FAIL(Error::special_error, "cannot create the pipes to the oracle");
    }
    // the parent's ends must not be inherited by the child
    SetHandleInformation(parent_out, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(parent_in, HANDLE_FLAG_INHERIT, 0);
    // the child reads and writes the pipes instead of a console
    STARTUPINFOA startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = child_in;
    startup.hStdOutput = child_out;
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    // CreateProcess edits the command line in place, so it gets a mutable copy
    PROCESS_INFORMATION info{};
    std::string mutable_command = command;
    if (!CreateProcessA(nullptr, mutable_command.data(), nullptr, nullptr, TRUE, 0, nullptr,
                        nullptr, &startup, &info)) {
        CORA_FAIL(Error::special_error, "cannot start the oracle process: " + command);
    }
    CloseHandle(child_in);
    CloseHandle(child_out);
    CloseHandle(info.hThread);
    // the parent talks to the child through C streams on its ends of the pipes
    oracle.handle = info.hProcess;
    oracle.out = _fdopen(_open_osfhandle(reinterpret_cast<intptr_t>(parent_out), _O_BINARY), "wb");
    oracle.in = _fdopen(
        _open_osfhandle(reinterpret_cast<intptr_t>(parent_in), _O_RDONLY | _O_BINARY), "rb");
    oracle.running = true;
}

void aux_wait(Process &oracle) {
    WaitForSingleObject(oracle.handle, INFINITE);
    CloseHandle(oracle.handle);
}

#else

// Starts `sh -c <command>` with its stdin and stdout on two pipes.
void aux_start(Process &oracle) {
    const char *command = aux_command();
    int to_child[2], from_child[2];
    if (pipe(to_child) || pipe(from_child)) {
        CORA_FAIL(Error::special_error, "cannot create the pipes to the oracle");
    }
    oracle.pid = fork();
    if (oracle.pid < 0) {
        CORA_FAIL(Error::special_error, "cannot start the oracle process");
    }
    if (oracle.pid == 0) {
        dup2(to_child[0], 0);
        dup2(from_child[1], 1);
        for (const int fd : {to_child[0], to_child[1], from_child[0], from_child[1]}) {
            close(fd);
        }
        execl("/bin/sh", "sh", "-c", command, static_cast<char *>(nullptr));
        _exit(127);
    }
    // the parent keeps the other ends
    close(to_child[0]);
    close(from_child[1]);
    oracle.out = fdopen(to_child[1], "w");
    oracle.in = fdopen(from_child[0], "r");
    oracle.running = true;
}

void aux_wait(Process &oracle) { waitpid(oracle.pid, nullptr, 0); }

#endif

/// The request line written and flushed. On POSIX, SIGPIPE is ignored meanwhile: an oracle that has
/// ended makes the write fail (EPIPE) instead of ending this process, and the read finds no answer.
void aux_write_line(Process &oracle, const std::string &line) {
#ifndef _WIN32
    struct sigaction ignore{}, previous{};
    ignore.sa_handler = SIG_IGN;
    sigemptyset(&ignore.sa_mask);
    sigaction(SIGPIPE, &ignore, &previous);
#endif
    fputs(line.c_str(), oracle.out);
    fflush(oracle.out);
#ifndef _WIN32
    // the handler of the program again
    sigaction(SIGPIPE, &previous, nullptr);
#endif
}

std::string aux_read_line(Process &oracle) {
    std::string line;
    int ch;
    // a response is one line
    while ((ch = fgetc(oracle.in)) != EOF && ch != '\n') {
        line += static_cast<char>(ch);
    }
    if (ch == EOF && line.empty()) {
        CORA_FAIL(Error::special_error, "the oracle process ended without answering");
    }
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    return line;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of set_default_dtype are wrong.
void aux_check_inputs(const std::string &dtype) {
    if (!(aux_known(dtype))) {
        CORA_FAIL(Error::wrong_value, aux_unknown(dtype));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Dtype -----------------------------------------------------------------------------------

void set_default_dtype(const std::string &dtype) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dtype);
    }

    std::lock_guard<std::mutex> lock(default_mutex);
    default_dtype = dtype;
}

std::string dtype() {
    if (scoped_dtype) {
        return *scoped_dtype;
    }
    std::lock_guard<std::mutex> lock(default_mutex);
    return default_dtype;
}

DTypeScope::DTypeScope(const std::string &dtype) : dtype_(dtype), previous_(scoped_dtype) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dtype);
    }

    if (dtype == "nearest") {
        warn(Warning::unsound,
             "the dtype 'nearest' rounds to nearest without any guarantee; use it "
             "only to compare with the lean backend");
    }
    scoped_dtype = &dtype_;
}

DTypeScope::~DTypeScope() { scoped_dtype = previous_; }


// Calls ------------------------------------------------------------------------------------

// Failures of the oracle surface as exceptions with its message.
Json call(const Json &request) {
    Process &oracle = oracle_process;
    if (!oracle.running) {
        aux_start(oracle);
    }
    aux_write_line(oracle, request.dump() + "\n");
    // one line per request, one per response
    const Json response = Json::parse(aux_read_line(oracle));
    // a failure is "ok": false with an "error" (the krylov ops reply their order test in "ok")
    const Json *ok = response.find("ok");
    const Json *error = response.find("error");
    if (!ok || (!ok->boolean && error)) {
        const std::string message = error ? error->text : "no message";
        CORA_FAIL(Error::special_error, "the oracle failed: " + message);
    }
    return response;
}

// The op list of `ping`, read at the first question.
bool serves(const std::string &op) {
    static std::mutex mutex;
    static std::set<std::string> ops;
    std::lock_guard<std::mutex> lock(mutex);
    if (ops.empty()) {
        const Json ping = call(Json::object().set("op", "ping"));
        for (const Json &name : ping.at("ops").items) {
            ops.insert(name.text);
        }
    }
    return ops.count(op) > 0;
}

void shutdown() {
    if (!oracle_process.running) {
        return;
    }
    fclose(oracle_process.out);
    fclose(oracle_process.in);
    aux_wait(oracle_process);
    oracle_process = Process{};
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
