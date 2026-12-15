// priv_run_process - a program run to its end, or killed at a time limit, with a memory limit
//
// The program gets an empty stdin, its stdout and stderr on two pipes and the environment of the
// server with the given variables set. It runs in a group of its own (a job object on Windows),
// so that at the time limit the kill ends its children too. The memory limit is one of the
// address space (RLIMIT_AS; on Windows the job's limit of the memory a process commits). A
// program without a path is looked up on PATH; one that is not found raises Error::install.
//
// Syntax:
//           result = priv_run_process(command, environment, timeout, memory);
//
// Inputs:
//           command - the program and its arguments
//           environment - variables to set, "NAME=value"
//           timeout - the seconds the program may run
//           memory - the megabytes of memory it may take; 0 for no limit
//
// Outputs:
//           result - its stdout and stderr, its exit code (minus the signal that ended it),
//             whether it was killed at the limit, and the seconds it ran
//
// See also: priv.h, priv_tool_run

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "global/mcp/private/priv.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
#include <cwchar>
#include <functional>
#include <thread>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <signal.h> // NOLINT(modernize-deprecated-headers): kill, which <csignal> lacks
#include <stdlib.h> // NOLINT(modernize-deprecated-headers): WEXITSTATUS and its kin
#include <sys/poll.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ; // NOLINT(readability-redundant-declaration): POSIX declares it nowhere
#endif

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Both systems ------------------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

/// The name of a variable "NAME=value".
std::string aux_name(const std::string &variable) { return variable.substr(0, variable.find('=')); }


// Windows with a job object and a thread per pipe -------------------------------------------------

#ifdef _WIN32

/// A running program: its process, its job and the readers of its two pipes.
struct Child {
    /// The process.
    HANDLE process = nullptr;
    /// The job that holds it and its children.
    HANDLE job = nullptr;
    /// The readers of stdout and stderr.
    std::thread readers[2];
};

/// UTF-8 as UTF-16.
std::wstring aux_wide(const std::string &text) {
    const int n =
        MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring wide(static_cast<std::size_t>(n), wchar_t{0});
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), wide.data(), n);
    return wide;
}

/// The command line of the arguments, quoted as the C runtime reads them back: each in quotes,
/// the backslashes before a quote and before the closing quote doubled.
std::wstring aux_command_line(const std::vector<std::string> &command) {
    const wchar_t quote = 0x22, backslash = 0x5C;
    std::wstring line;
    for (const std::string &argument : command) {
        line += std::wstring(line.empty() ? 0 : 1, wchar_t{0x20}) + quote;
        std::size_t backslashes = 0;
        for (const wchar_t c : aux_wide(argument)) {
            backslashes = c == backslash ? backslashes + 1 : 0;
            line +=
                c == quote ? std::wstring(backslashes + 1, backslash) + quote : std::wstring(1, c);
        }
        line += std::wstring(backslashes, backslash) + quote;
    }
    return line;
}

/// The environment block of the server's variables with the given ones set.
std::wstring aux_environment(const std::vector<std::string> &environment) {
    std::wstring block;
    wchar_t *const strings = GetEnvironmentStringsW();
    for (const wchar_t *p = strings; *p; p += wcslen(p) + 1) {
        const std::wstring variable(p);
        bool replaced = false;
        for (const std::string &v : environment) {
            replaced = replaced || variable.rfind(aux_wide(aux_name(v)) + L"=", 0) == 0;
        }
        block += replaced ? L"" : variable + wchar_t{0};
    }
    FreeEnvironmentStringsW(strings);
    for (const std::string &v : environment) {
        block += aux_wide(v) + wchar_t{0};
    }
    return block + wchar_t{0};
}

/// Reads a pipe to its end into `out`.
void aux_read(HANDLE pipe, std::string &out) {
    char buffer[4096];
    DWORD n = 0;
    while (ReadFile(pipe, buffer, sizeof(buffer), &n, nullptr) && n > 0) {
        out.append(buffer, n);
    }
    CloseHandle(pipe);
}

/// Starts the program suspended in a job with the memory limit, its output on two pipes.
Child aux_start(const std::vector<std::string> &command,
                const std::vector<std::string> &environment, int64_t memory,
                ProcessResult &result) {
    // the pipes of stdout and stderr, whose read ends stay with the server
    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE read_ends[2], write_ends[2];
    for (int k = 0; k < 2; ++k) {
        if (!CreatePipe(&read_ends[k], &write_ends[k], &inheritable, 0)) {
            CORA_FAIL(Error::special_error, "cannot create the pipes of a process");
        }
        SetHandleInformation(read_ends[k], HANDLE_FLAG_INHERIT, 0);
    }
    HANDLE nothing = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 &inheritable, OPEN_EXISTING, 0, nullptr);
    // the job: its processes end when it is closed; the memory each may commit
    Child child;
    child.job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (memory > 0) {
        limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        limits.ProcessMemoryLimit = static_cast<SIZE_T>(memory) * 1024 * 1024;
    }
    SetInformationJobObject(child.job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
    // the process, suspended until it is in the job
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = nothing;
    startup.hStdOutput = write_ends[0];
    startup.hStdError = write_ends[1];
    PROCESS_INFORMATION info{};
    std::wstring line = aux_command_line(command);
    std::wstring block = aux_environment(environment);
    const BOOL started =
        CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE,
                       CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW,
                       block.data(), nullptr, &startup, &info);
    // the child's ends are its own now; a program that did not start is an error
    CloseHandle(write_ends[0]);
    CloseHandle(write_ends[1]);
    CloseHandle(nothing);
    if (!started) {
        CloseHandle(read_ends[0]);
        CloseHandle(read_ends[1]);
        CloseHandle(child.job);
        CORA_FAIL(Error::install,
                  "cannot start '" + command.front() + "': it is not on PATH or cannot run");
    }
    // in the job, it runs; a thread reads each pipe
    AssignProcessToJobObject(child.job, info.hProcess);
    ResumeThread(info.hThread);
    CloseHandle(info.hThread);
    child.process = info.hProcess;
    child.readers[0] = std::thread(aux_read, read_ends[0], std::ref(result.out));
    child.readers[1] = std::thread(aux_read, read_ends[1], std::ref(result.err));
    return child;
}

/// Waits for the end or the deadline (then the job is ended), the output read, the exit code.
void aux_finish(Child &child, Clock::time_point deadline, ProcessResult &result) {
    const auto left =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
    if (WaitForSingleObject(child.process,
                            static_cast<DWORD>(left.count() > 0 ? left.count() : 0)) ==
        WAIT_TIMEOUT) {
        result.timed_out = true;
        TerminateJobObject(child.job, 1);
        WaitForSingleObject(child.process, INFINITE);
    }
    child.readers[0].join();
    child.readers[1].join();
    DWORD code = 0;
    GetExitCodeProcess(child.process, &code);
    result.exit_code = static_cast<int>(code);
    CloseHandle(child.process);
    CloseHandle(child.job);
}

#else


// POSIX with a process group ----------------------------------------------------------------------

/// A running program: its process (the leader of its group) and the read ends of its pipes.
struct Child {
    /// The process.
    pid_t pid = -1;
    /// The read ends of stdout and stderr; -1 when closed.
    int fds[2] = {-1, -1};
};

/// The program on PATH (a name without '/'), else as given; Error::install if it is not there.
std::string aux_resolve(const std::string &program) {
    const char *path = std::getenv("PATH");
    std::vector<std::string> candidates = {program};
    if (program.find('/') == std::string::npos) {
        candidates.clear();
        const std::string folders = path ? path : "";
        for (std::size_t start = 0; start <= folders.size();) {
            const std::size_t end = std::min(folders.find(':', start), folders.size());
            const std::string folder = folders.substr(start, end - start);
            candidates.push_back((folder.empty() ? "." : folder) + "/" + program);
            start = end + 1;
        }
    }
    for (const std::string &candidate : candidates) {
        if (access(candidate.c_str(), X_OK) == 0) {
            return candidate;
        }
    }
    CORA_FAIL(Error::install, "cannot start '" + program + "': it is not on PATH or cannot run");
}

/// The server's environment with the given variables set.
std::vector<std::string> aux_environment(const std::vector<std::string> &environment) {
    std::vector<std::string> variables;
    for (char **p = environ; *p; ++p) {
        bool replaced = false;
        for (const std::string &v : environment) {
            replaced = replaced || aux_name(*p) == aux_name(v);
        }
        if (!replaced) {
            variables.emplace_back(*p);
        }
    }
    variables.insert(variables.end(), environment.begin(), environment.end());
    return variables;
}

/// The pointers of strings, ending with null, as execve takes them.
std::vector<char *> aux_pointers(std::vector<std::string> &strings) {
    std::vector<char *> pointers;
    pointers.reserve(strings.size() + 1);
    for (std::string &s : strings) {
        pointers.push_back(s.data());
    }
    pointers.push_back(nullptr);
    return pointers;
}

/// Forks the program into a group of its own with the memory limit, its output on two pipes.
/// Between fork and exec the child calls only async-signal-safe functions.
Child aux_start(const std::vector<std::string> &command,
                const std::vector<std::string> &environment, int64_t memory, ProcessResult &) {
    // what exec needs, prepared before the fork: the path, the arguments, the environment
    std::string program = aux_resolve(command.front());
    std::vector<std::string> arguments = command;
    std::vector<std::string> variables = aux_environment(environment);
    const std::vector<char *> argv = aux_pointers(arguments);
    const std::vector<char *> envp = aux_pointers(variables);
    // the pipes of stdout and stderr, then the child
    int out[2], err[2];
    if (pipe(out) != 0 || pipe(err) != 0) {
        CORA_FAIL(Error::special_error, "cannot create the pipes of a process");
    }
    Child child;
    child.pid = fork();
    if (child.pid < 0) {
        CORA_FAIL(Error::special_error, "cannot start a process");
    }
    // the child: its own group, the memory limit, the pipes as stdout and stderr, the program
    if (child.pid == 0) {
        setpgid(0, 0);
        if (memory > 0) {
            const rlim_t bytes = static_cast<rlim_t>(memory) * 1024 * 1024;
            const rlimit limit{bytes, bytes};
            setrlimit(RLIMIT_AS, &limit);
        }
        const int nothing = open("/dev/null", O_RDONLY);
        dup2(nothing, 0);
        dup2(out[1], 1);
        dup2(err[1], 2);
        for (const int fd : {nothing, out[0], out[1], err[0], err[1]}) {
            close(fd);
        }
        execve(program.c_str(), argv.data(), envp.data());
        _exit(127);
    }
    // the parent sets the group too, so that a kill right after the fork reaches it
    setpgid(child.pid, child.pid);
    close(out[1]);
    close(err[1]);
    child.fds[0] = out[0];
    child.fds[1] = err[0];
    return child;
}


// POSIX output and exit ---------------------------------------------------------------------------

/// Reads what is there of the open pipes, waiting at most `wait` milliseconds; closes a pipe at
/// its end.
void aux_read(Child &child, int wait, ProcessResult &result) {
    pollfd fds[2] = {{child.fds[0], POLLIN, 0}, {child.fds[1], POLLIN, 0}};
    if (poll(fds, 2, wait) <= 0) {
        return;
    }
    for (int k = 0; k < 2; ++k) {
        char buffer[4096];
        const auto n =
            fds[k].revents && child.fds[k] >= 0 ? read(child.fds[k], buffer, sizeof(buffer)) : -1;
        if (n > 0) {
            (k == 0 ? result.out : result.err).append(buffer, static_cast<std::size_t>(n));
        } else if (fds[k].revents && child.fds[k] >= 0 && !(n < 0 && errno == EINTR)) {
            close(child.fds[k]);
            child.fds[k] = -1;
        }
    }
}

/// Reads the output until both pipes end; at the deadline the group is killed and what is left
/// read for at most a second. Then the exit code.
void aux_finish(Child &child, Clock::time_point deadline, ProcessResult &result) {
    Clock::time_point drain = Clock::time_point::max();
    while ((child.fds[0] >= 0 || child.fds[1] >= 0) && Clock::now() < drain) {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
        if (left.count() <= 0 && !result.timed_out) {
            result.timed_out = true;
            kill(-child.pid, SIGKILL);
            drain = Clock::now() + std::chrono::seconds(1);
        }
        aux_read(child,
                 result.timed_out ? 100 : static_cast<int>(left.count() > 100 ? 100 : left.count()),
                 result);
    }
    for (const int fd : child.fds) {
        if (fd >= 0) {
            close(fd);
        }
    }
    int status = 0;
    waitpid(child.pid, &status, 0);
    result.exit_code = WIFEXITED(status)     ? WEXITSTATUS(status)
                       : WIFSIGNALED(status) ? -WTERMSIG(status)
                                             : -1;
}

#endif

} // namespace


// ===========================================  MAIN  =========================================== //

ProcessResult priv_run_process(const std::vector<std::string> &command,
                               const std::vector<std::string> &environment, double timeout,
                               int64_t memory) {
    // 1. the clock and the deadline
    ProcessResult result;
    const Clock::time_point start = Clock::now();
    const auto limit =
        std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(timeout));
    // 2. the program, in a group that a kill ends whole, its output on two pipes
    Child child = aux_start(command, environment, memory, result);
    // 3. its output until it ends or the time is up, and its exit code
    aux_finish(child, start + limit, result);
    // 4. the seconds it ran
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
