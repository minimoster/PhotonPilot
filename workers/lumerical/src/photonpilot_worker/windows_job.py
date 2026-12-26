"""Windows-only process containment. Never run job code before assignment."""
import ctypes as c
import subprocess
from ctypes.wintypes import BOOL, DWORD, HANDLE, LPCWSTR, LPVOID


class BasicLimits(c.Structure):
    _fields_ = [
        ("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", DWORD),
        ("min_ws", c.c_size_t), ("max_ws", c.c_size_t), ("active", DWORD),
        ("affinity", c.c_size_t), ("priority", DWORD), ("scheduling", DWORD),
    ]


class ExtendedLimits(c.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io_counters", c.c_uint64 * 6),
        ("process_memory", c.c_size_t), ("job_memory", c.c_size_t),
        ("peak_process", c.c_size_t), ("peak_job", c.c_size_t),
    ]


class ThreadEntry(c.Structure):
    _fields_ = [(name, DWORD) for name in
                ("size", "usage", "tid", "pid", "priority", "delta", "flags")]


kernel = c.WinDLL("kernel32", use_last_error=True)


def api(name, result, *args):
    fn = getattr(kernel, name)
    fn.restype = result
    fn.argtypes = args
    return fn


create = api("CreateJobObjectW", HANDLE, LPVOID, LPCWSTR)
configure = api("SetInformationJobObject", BOOL, HANDLE, DWORD, LPVOID, DWORD)
assign = api("AssignProcessToJobObject", BOOL, HANDLE, HANDLE)
terminate = api("TerminateJobObject", BOOL, HANDLE, DWORD)
close = api("CloseHandle", BOOL, HANDLE)
snapshot = api("CreateToolhelp32Snapshot", HANDLE, DWORD, DWORD)
first = api("Thread32First", BOOL, HANDLE, c.POINTER(ThreadEntry))
following = api("Thread32Next", BOOL, HANDLE, c.POINTER(ThreadEntry))
open_thread = api("OpenThread", HANDLE, DWORD, BOOL, DWORD)
resume = api("ResumeThread", DWORD, HANDLE)


def checked(value):
    if not value:
        raise c.WinError(c.get_last_error())
    return value


def resume_primary(pid):
    # Popen closes the initial thread handle. The suspended process has
    # exactly one primary thread before it starts executing user code.
    threads = snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
    if threads == HANDLE(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        entry = ThreadEntry(c.sizeof(ThreadEntry))
        checked(first(threads, c.byref(entry)))
        while entry.pid != pid:
            entry.size = c.sizeof(entry)
            checked(following(threads, c.byref(entry)))
        thread = checked(open_thread(0x2, False, entry.tid))  # THREAD_SUSPEND_RESUME
        try:
            if resume(thread) != 1:
                raise RuntimeError("Unexpected primary thread suspend count")
        finally:
            checked(close(thread))
    finally:
        checked(close(threads))


def start(command, **kwargs):
    job = checked(create(None, None))
    process = None
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        checked(configure(job, 9, c.byref(limits), c.sizeof(limits)))
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | 0x4  # CREATE_SUSPENDED
        process = subprocess.Popen(command, creationflags=flags, **kwargs)
        # A restrictive enclosing job can reject nesting. Fail closed.
        checked(assign(job, int(process._handle)))
        process._worker_job = job
        resume_primary(process.pid)
        return process
    except BaseException:
        try:
            if process is not None:
                process.kill()
                process.wait(timeout=10)
        finally:
            checked(close(job))
        raise


def stop(process):
    job = vars(process).pop("_worker_job", None)
    if job is None:
        return False
    try:
        stopped = terminate(job, 1)
    finally:
        closed = close(job)
        if not closed:
            process._worker_job = job
    return stopped and closed
