"""Helpers for running solver calls with per-process time and memory limits."""

from __future__ import annotations

import multiprocessing as mp
import queue
import traceback
from typing import Any, Callable

try:
    import resource
except ImportError:  # pragma: no cover - not expected on macOS/Linux
    resource = None


def _apply_memory_limit(memory_limit_mb: int | float | None) -> None:
    if resource is None or memory_limit_mb is None:
        return

    limit_bytes = int(memory_limit_mb * 1024 * 1024)
    limit_names = ("RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_RSS")

    for limit_name in limit_names:
        if not hasattr(resource, limit_name):
            continue

        limit_kind = getattr(resource, limit_name)
        try:
            _, hard = resource.getrlimit(limit_kind)
            if hard in (-1, resource.RLIM_INFINITY):
                new_limit = limit_bytes
            else:
                new_limit = min(limit_bytes, hard)
            resource.setrlimit(limit_kind, (new_limit, new_limit))
        except (OSError, ValueError):
            continue


def _solver_worker(
    result_queue: mp.Queue,
    solver: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    memory_limit_mb: int | float | None,
) -> None:
    try:
        _apply_memory_limit(memory_limit_mb)
        result_queue.put({"status": "ok", "result": solver(*args, **kwargs)})
    except MemoryError as exc:
        result_queue.put(
            {
                "status": "memory_limit",
                "error": f"Memory limit exceeded ({memory_limit_mb} MB): {exc}",
            }
        )
    except BaseException as exc:  # pragma: no cover - depends on solver failures
        result_queue.put(
            {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )


def _stop_process(process: mp.Process) -> None:
    if not process.is_alive():
        return

    process.terminate()
    process.join(1)

    if process.is_alive() and hasattr(process, "kill"):
        process.kill()
        process.join(1)


def run_with_limits(
    solver: Callable[..., Any],
    *,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    timeout_s: int | float | None = None,
    memory_limit_mb: int | float | None = None,
) -> dict[str, Any]:
    """Run a solver in a child process and return either its result or a limit error."""
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    process = ctx.Process(
        target=_solver_worker,
        args=(result_queue, solver, args, kwargs or {}, memory_limit_mb),
    )

    process.start()
    process.join(timeout_s)

    if process.is_alive():
        _stop_process(process)
        result_queue.close()
        result_queue.join_thread()
        return {
            "status": "timeout",
            "error": f"Timed out after {timeout_s} seconds",
        }

    try:
        payload = result_queue.get_nowait()
    except queue.Empty:
        payload = None
    finally:
        result_queue.close()
        result_queue.join_thread()

    if payload is not None:
        return payload

    if process.exitcode == 0:
        return {
            "status": "error",
            "error": "Solver process exited without returning a result.",
        }

    if process.exitcode is not None and process.exitcode < 0:
        return {
            "status": "error",
            "error": f"Solver process terminated by signal {-process.exitcode}.",
        }

    return {
        "status": "error",
        "error": f"Solver process exited with code {process.exitcode}.",
    }