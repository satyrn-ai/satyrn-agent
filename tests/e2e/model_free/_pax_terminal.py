"""Minimal real-PTY driver for model-free Pax child tests."""

import contextlib
import errno
import os
import pty
import re
import select
import signal
import time
from collections.abc import Generator
from pathlib import Path

_ANSI = re.compile(rb"\x1b(?:\[[0-?]*[ -/]*[@-~]|\].*?(?:\x07|\x1b\\))", re.DOTALL)


class PaxTerminal:
    """Drive one child through a pseudo-terminal and retain its searchable transcript."""

    def __init__(self, command: list[str], *, cwd: Path, env: dict[str, str], timeout: float = 30) -> None:
        self.transcript = ""
        self.raw = bytearray()
        self.timeout = timeout
        self._closed = False
        self.pid, self.master = pty.fork()
        if self.pid == 0:
            try:
                os.chdir(cwd)
                os.execvpe(command[0], command, env)
            except OSError as error:
                os.write(2, f"child exec failed: {error}\n".encode())
                os._exit(127)
        os.set_blocking(self.master, False)

    def send(self, text: str) -> None:
        os.write(self.master, text.encode())

    def _append(self, chunk: bytes) -> None:
        self.raw.extend(chunk)
        self.transcript = _ANSI.sub(b"", bytes(self.raw)).decode(errors="replace").replace("\r", "")

    def _read(self, marker: str) -> bytes | None:
        try:
            chunk = os.read(self.master, 65536)
        except BlockingIOError:
            return None
        except OSError as error:
            if error.errno == errno.EIO:
                raise AssertionError(f"PTY closed before {marker!r}:\n{self.transcript[-8000:]}") from error
            raise
        if not chunk:
            raise AssertionError(f"PTY ended before {marker!r}:\n{self.transcript[-8000:]}")
        return chunk

    def expect(self, marker: str, *, after: int = 0, timeout: float | None = None) -> int:
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while (position := self.transcript.find(marker, after)) < 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"did not see {marker!r} in PTY output:\n{self.transcript[-8000:]}")
            readable, _, _ = select.select([self.master], [], [], min(0.1, remaining))
            if readable and (chunk := self._read(marker)) is not None:
                self._append(chunk)
        return position + len(marker)

    def expect_idle(self, marker: str, *, after: int = 0, quiet: float = 0.2, timeout: float = 10) -> int:
        """Wait for a status marker and the remaining terminal redraw to settle."""
        position = self.expect(marker, after=after)
        deadline = time.monotonic() + quiet
        expiry = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return position
            if time.monotonic() >= expiry:
                raise AssertionError(f"PTY kept writing after {marker!r}:\n{self.transcript[-8000:]}")
            readable, _, _ = select.select([self.master], [], [], remaining)
            if not readable:
                continue
            if (chunk := self._read(f"after {marker!r}")) is not None:
                self._append(chunk)
                deadline = time.monotonic() + quiet

    def wait_exit(self, *, timeout: float = 10) -> int:
        deadline = time.monotonic() + timeout
        while True:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self._closed = True
                return os.waitstatus_to_exitcode(status)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"Pax did not exit:\n{self.transcript[-8000:]}")
            readable, _, _ = select.select([self.master], [], [], min(0.1, remaining))
            if not readable:
                continue
            try:
                chunk = os.read(self.master, 65536)
            except BlockingIOError:
                continue
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
            else:
                self._append(chunk)

    def close(self) -> None:
        """Stop the pty child and its process group.

        ``pty.fork`` makes the child a session leader, so its process group
        contains the pax child it starts. Kill the group so a pax descendant
        that ignores ``SIGHUP`` stays stopped after ``close()``. Limit the wait
        to 5 seconds so a child that stalls in the kernel cannot block the test
        session without a bound.
        """
        if self._closed:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.pid, signal.SIGKILL)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            pid, _ = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                break
            time.sleep(0.02)
        self._closed = True


@contextlib.contextmanager
def running_pax(command: list[str], *, cwd: Path, env: dict[str, str], artifact: Path) -> Generator[PaxTerminal]:
    terminal = PaxTerminal(command, cwd=cwd, env=env)
    try:
        yield terminal
    except BaseException:
        artifact.write_bytes(terminal.raw)
        raise
    finally:
        terminal.close()
        os.close(terminal.master)
