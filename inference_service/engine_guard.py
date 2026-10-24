"""Exec a private engine, and kill it if its owning model service disappears."""
import ctypes
import os
import signal
import sys


def main():
    parent = int(sys.argv[1])
    # Linux PR_SET_PDEATHSIG survives exec. Check the race where the parent
    # disappeared before prctl installed the signal.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    if os.getppid() != parent:
        raise SystemExit("model service exited before private engine startup")
    os.execvpe(sys.argv[2], sys.argv[2:], os.environ)


if __name__ == "__main__":
    main()
