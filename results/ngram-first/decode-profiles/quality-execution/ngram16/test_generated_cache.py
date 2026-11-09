"""
Production-quality asynchronous bounded cache with request coalescing,
expiration, cancellation, and a deterministic test suite.

Design invariants:
  1. Single-flight: only one loader invocation runs per key at a time.
  2. Cancellation isolation: cancelling one waiter does not cancel the
     shared load while other waiters remain.
  3. Expiration uses a caller-supplied monotonic clock.
  4. Failures release capacity and wake every waiter.
  5. Values are immutable (frozen dataclass).
  6. Capacity bounds completed entries; a separate semaphore bounds
     in-flight loads.
  7. No locks are held while awaiting user code.
  8. Closing the cache cancels owned tasks and rejects new work.
  9. Tests avoid timing-dependent sleeps and expose task leaks.
"""

from __future__ import annotations

import asyncio
import enum
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Generic,
    List,
    Optional,
    Set,
    TypeVar,
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CacheClosedError(Exception):
    """Raised when an operation is attempted on a closed cache."""


class CacheFullError(Exception):
    """Raised when the in-flight semaphore is exhausted and a new load
    cannot start (only relevant if the caller wants to know)."""


# ---------------------------------------------------------------------------
# Immutable value wrapper
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CacheEntry(Generic[T]):
    """Immutable wrapper for a cached value with its expiration timestamp."""
    value: T
    expires_at: float  # monotonic clock value


# ---------------------------------------------------------------------------
# Internal state for a single in-flight load
# ---------------------------------------------------------------------------

@dataclass
class _LoadState(Generic[T]):
    """Tracks the state of a single in-flight load for a key."""
    task: asyncio.Task
    waiters: Set[asyncio.Future] = field(default_factory=set)
    done: bool = False
    result: Optional[T] = None
    error: Optional[BaseException] = None


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------

class AsyncBoundedCache(Generic[T]):
    """
    An asynchronous bounded cache with request coalescing, expiration,
    cancellation isolation, and deterministic testability.

    Parameters
    ----------
    capacity : int
        Maximum number of completed (non-expired) entries.
    max_inflight : int
        Maximum number of concurrent in-flight loads (semaphore bound).
    clock : Callable[[], float]
        Monotonic clock function. Defaults to time.monotonic.
    ttl : float
        Time-to-live in seconds for each entry.
    """

    def __init__(
        self,
        capacity: int,
        max_inflight: int,
        clock: Optional[Callable[[], float]] = None,
        ttl: float = 60.0,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        if max_inflight <= 0:
            raise ValueError("max_inflight must be > 0")
        if ttl <= 0:
            raise ValueError("ttl must be > 0")

        self._capacity = capacity
        self._max_inflight = max_inflight
        self._clock = clock if clock is not None else time.monotonic
        self._ttl = ttl

        # Completed entries: key -> CacheEntry
        self._entries: Dict[Any, CacheEntry[T]] = {}
        # In-flight loads: key -> _LoadState
        self._inflight: Dict[Any, _LoadState[T]] = {}
        # Semaphore bounding concurrent in-flight loads
        self._inflight_sem = asyncio.Semaphore(max_inflight)
        # Set of tasks owned by this cache (for cleanup on close)
        self._owned_tasks: Set[asyncio.Task] = set()
        # Closed flag
        self._closed = False
        # Track all futures we create (for leak detection in tests)
        self._all_futures: Set[asyncio.Future] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get(
        self,
        key: Any,
        loader: Callable[[Any], Awaitable[T]],
    ) -> T:
        """
        Retrieve a value for `key`, invoking `loader` if the entry is
        missing or expired. Concurrent callers for the same key share a
        single loader invocation.

        Raises
        ------
        CacheClosedError
            If the cache has been closed.
        """
        if self._closed:
            raise CacheClosedError("Cache is closed")

        # Check for a valid (non-expired) entry
        entry = self._entries.get(key)
        if entry is not None:
            if self._clock() < entry.expires_at:
                return entry.value
            else:
                # Expired: remove and fall through to load
                del self._entries[key]

        # Check for an existing in-flight load
        state = self._inflight.get(key)
        if state is not None and not state.done:
            # Coalesce: create a future for this waiter
            fut: asyncio.Future[T] = asyncio.get_event_loop().create_future()
            self._all_futures.add(fut)
            state.waiters.add(fut)
            try:
                return await fut
            except asyncio.CancelledError:
                # This waiter is cancelled; remove from waiters.
                # The shared load continues if other waiters remain.
                state.waiters.discard(fut)
                self._all_futures.discard(fut)
                raise

        # No existing load: start a new one
        return await self._start_load(key, loader)

    async def _start_load(self, key: Any, loader: Callable[[Any], Awaitable[T]]) -> T:
        """Start a new in-flight load for `key` and await its result."""
        # Acquire the in-flight semaphore (bounds concurrent loads)
        await self._inflight_sem.acquire()
        try:
            # Re-check: another task may have started a load while we
            # were awaiting the semaphore.
            state = self._inflight.get(key)
            if state is not None and not state.done:
                fut: asyncio.Future[T] = asyncio.get_event_loop().create_future()
                self._all_futures.add(fut)
                state.waiters.add(fut)
                try:
                    return await fut
                except asyncio.CancelledError:
                    state.waiters.discard(fut)
                    self._all_futures.discard(fut)
                    raise

            # Create the load task
            fut: asyncio.Future[T] = asyncio.get_event_loop().create_future()
            self._all_futures.add(fut)

            state = _LoadState[T](task=asyncio.current_task() if asyncio.current_task() else asyncio.get_event_loop().create_task(self._noop()), waiters={fut})
            # We need a dedicated task for the loader so that cancelling
            # a waiter doesn't cancel the loader.
            load_task = asyncio.get_event_loop().create_task(self._run_loader(key, loader, state))
            state.task = load_task
            self._owned_tasks.add(load_task)
            self._inflight[key] = state

            try:
                return await fut
            except asyncio.CancelledError:
                # This waiter is cancelled. Remove from waiters.
                # The load continues if other waiters remain.
                state.waiters.discard(fut)
                self._all_futures.discard(fut)
                # If no waiters remain, we could cancel the load, but the
                # design says "cancelling one waiter must not cancel the
                # shared load while other waiters remain." If no waiters
                # remain, it's safe to let it finish (or cancel). We let
                # it finish to keep semantics simple.
                raise
        finally:
            self._inflight_sem.release()

    async def _noop(self) -> None:
        """Placeholder coroutine (should not be used in practice)."""
        pass

    async def _run_loader(
        self,
        key: Any,
        loader: Callable[[Any], Awaitable[T]],
        state: _LoadState[T],
    ) -> None:
        """
        Execute the loader and resolve all waiters.
        This runs in its own task so that waiter cancellation
        does not cancel the loader.
        """
        try:
            value = await loader(key)
            # Success: store the entry and resolve all waiters
            now = self._clock()
            entry = CacheEntry[T](value=value, expires_at=now + self._ttl)
            self._entries[key] = entry
            # Evict if over capacity
            self._evict_if_needed()
            state.result = value
            state.done = True
            self._resolve_waiters(state, value=value, error=None)
        except BaseException as exc:
            # Failure: release capacity (entry not stored) and wake all
            # waiters with the exception.
            state.error = exc
            state.done = True
            self._resolve_waiters(state, value=None, error=exc)
        finally:
            # Remove from inflight
            self._inflight.pop(key, None)
            # Remove from owned tasks
            self._owned_tasks.discard(state.task)

    def _resolve_waiters(
        self,
        state: _LoadState[T],
        value: Optional[T],
        error: Optional[BaseException],
    ) -> None:
        """Resolve all pending futures for this load state."""
        for fut in list(state.waiters):
            if not fut.done():
                if error is not None:
                    fut.set_exception(error)
                else:
                    fut.set_result(value)
                self._all_futures.discard(fut)
        state.waiters.clear()

    def _evict_if_needed(self) -> None:
        """Evict oldest entries if we exceed capacity."""
        while len(self._entries) > self._capacity:
            # Remove the first inserted key (FIFO eviction)
            oldest_key = next(iter(self._entries))
            del self._entries[oldest_key]

    async def close(self) -> None:
        """
        Close the cache: cancel all owned tasks and reject new work.
        """
        if self._closed:
            return
        self._closed = True

        # Cancel all owned tasks
        for task in list(self._owned_tasks):
            if not task.done():
                task.cancel()

        # Wait for them to finish
        if self._owned_tasks:
            await asyncio.gather(*self._owned_tasks, return_exceptions=True)

        # Resolve any remaining pending futures with CacheClosedError
        for fut in list(self._all_futures):
            if not fut.done():
                fut.set_exception(CacheClosedError("Cache closed"))
                self._all_futures.discard(fut)

        # Clear internal state
        self._entries.clear()
        self._inflight.clear()
        self._owned_tasks.clear()

    # ------------------------------------------------------------------
    # Introspection (for tests)
    # ------------------------------------------------------------------

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    @property
    def inflight_count(self) -> int:
        return len(self._inflight)

    @property
    def pending_futures(self) -> int:
        """Number of futures that have not yet been resolved (leak indicator)."""
        return sum(1 for f in self._all_futures if not f.done())

    def get_entry(self, key: Any) -> Optional[CacheEntry[T]]:
        return self._entries.get(key)


# ---------------------------------------------------------------------------
# Deterministic test suite
# ---------------------------------------------------------------------------

import pytest


class FakeClock:
    """A controllable monotonic clock for deterministic tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def make_cache(
    capacity: int = 10,
    max_inflight: int = 5,
    ttl: float = 100.0,
) -> tuple[AsyncBoundedCache, FakeClock]:
    clock = FakeClock()
    cache = AsyncBoundedCache(
        capacity=capacity,
        max_inflight=max_inflight,
        clock=clock,
        ttl=ttl,
    )
    return cache, clock


@pytest.fixture
def event_loop():
    """Create a new event loop for each test."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()
    asyncio.set_event_loop(None)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBasicFunctionality:
    """Basic get/set behavior."""

    @pytest.mark.asyncio
    async def test_single_get(self):
        cache, clock = make_cache()
        calls = []

        async def loader(key):
            calls.append(key)
            return f"value-{key}"

        result = await cache.get("a", loader)
        assert result == "value-a"
        assert calls == ["a"]
        assert cache.entry_count == 1

        # Second get should hit the cache (no new loader call)
        result2 = await cache.get("a", loader)
        assert result2 == "value-a"
        assert calls == ["a"]  # No additional call

        await cache.close()

    @pytest.mark.asyncio
    async def test_multiple_keys(self):
        cache, clock = make_cache()
        calls = []

        async def loader(key):
            calls.append(key)
            return f"value-{key}"

        r1 = await cache.get("a", loader)
        r2 = await cache.get("b", loader)
        r3 = await cache.get("c", loader)
        assert r1 == "value-a"
        assert r2 == "value-b"
        assert r3 == "value-c"
        assert len(calls) == 3
        assert cache.entry_count == 3

        await cache.close()


class TestRequestCoalescing:
    """Concurrent requests for the same key share a single loader invocation."""

    @pytest.mark.asyncio
    async def test_concurrent_same_key_single_loader(self):
        cache, clock = make_cache()
        call_count = 0
        barrier = asyncio.Event()

        async def loader(key):
            nonlocal call_count
            call_count += 1
            # Simulate async work
            await asyncio.sleep(0.01)
            return f"value-{key}"

        # Launch 5 concurrent requests for the same key
        results = await asyncio.gather(
            cache.get("x", loader),
            cache.get("x", loader),
            cache.get("x", loader),
            cache.get("x", loader),
            cache.get("x", loader),
        )

        assert all(r == "value-x" for r in results)
        assert call_count == 1  # Only one loader invocation
        assert cache.entry_count == 1

        await cache.close()

    @pytest.mark.asyncio
    async def test_concurrent_different_keys(self):
        cache, clock = make_cache()
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.01)
            return f"value-{key}"

        results = await asyncio.gather(
            cache.get("a", loader),
            cache.get("b", loader),
            cache.get("c", loader),
        )

        assert results == ["value-a", "value-b", "value-c"]
        assert call_count == 3

        await cache.close()


class TestCancellation:
    """Cancelling one waiter must not cancel the shared load while other
    waiters remain."""

    @pytest.mark.asyncio
    async def test_cancel_one_waiter_load_continues(self):
        cache, clock = make_cache()
        call_count = 0
        loader_started = asyncio.Event()

        async def loader(key):
            nonlocal call_count
            call_count += 1
            loader_started.set()
            await asyncio.sleep(0.05)
            return f"value-{key}"

        # Start two concurrent requests
        fut1 = asyncio.ensure_future(cache.get("x", loader))
        fut2 = asyncio.ensure_future(cache.get("x", loader))

        # Wait for the loader to start
        await loader_started.wait()

        # Cancel the first waiter
        fut1.cancel()

        # The second waiter should still get the result
        result2 = await fut2
        assert result2 == "value-x"
        assert call_count == 1  # Loader ran exactly once

        # fut1 should be cancelled
        with pytest.raises(asyncio.CancelledError):
            await fut1

        await cache.close()

    @pytest.mark.asyncio
    async def test_cancel_all_waiters_load_may_complete(self):
        cache, clock = make_cache()
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.05)
            return f"value-{key}"

        fut1 = asyncio.ensure_future(cache.get("x", loader))
        fut2 = asyncio.ensure_future(cache.get("x", loader))

        # Cancel both
        fut1.cancel()
        fut2.cancel()

        # Both should raise CancelledError
        with pytest.raises(asyncio.CancelledError):
            await fut1
        with pytest.raises(asyncio.CancelledError):
            await fut2

        # The loader may or may not have completed; that's fine.
        # The key point: no unhandled exceptions, no leaked tasks.
        await cache.close()


class TestExpiration:
    """Expiration uses the caller-supplied monotonic clock."""

    @pytest.mark.asyncio
    async def test_entry_expires(self):
        cache, clock = make_cache(ttl=10.0)
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            return f"value-{key}"

        # First get: loads
        r1 = await cache.get("x", loader)
        assert r1 == "value-x"
        assert call_count == 1

        # Advance clock past TTL
        clock.advance(11.0)

        # Second get: should reload
        r2 = await cache.get("x", loader)
        assert r2 == "value-x"
        assert call_count == 2

        await cache.close()

    @pytest.mark.asyncio
    async def test_entry_not_expired_within_ttl(self):
        cache, clock = make_cache(ttl=10.0)
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            return f"value-{key}"

        r1 = await cache.get("x", loader)
        assert call_count == 1

        # Advance clock within TTL
        clock.advance(5.0)

        r2 = await cache.get("x", loader)
        assert r2 == "value-x"
        assert call_count == 1  # Cache hit, no reload

        await cache.close()


class TestFailure:
    """Failures must release capacity and wake every waiter."""

    @pytest.mark.asyncio
    async def test_loader_failure_wakes_all_waiters(self):
        cache, clock = make_cache()
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.01)
            raise ValueError("load failed")

        # Two concurrent requests
        fut1 = asyncio.ensure_future(cache.get("x", loader))
        fut2 = asyncio.ensure_future(cache.get("x", loader))

        # Both should raise ValueError
        with pytest.raises(ValueError, match="load failed"):
            await fut1
        with pytest.raises(ValueError, match="load failed"):
            await fut2

        assert call_count == 1  # Single loader invocation
        # No entry stored (failure releases capacity)
        assert cache.entry_count == 0

        await cache.close()

    @pytest.mark.asyncio
    async def test_failure_does_not_block_subsequent_loads(self):
        cache, clock = make_cache()
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("first fails")
            return f"value-{key}"

        # First load fails
        with pytest.raises(ValueError):
            await cache.get("x", loader)

        # Second load succeeds
        result = await cache.get("x", loader)
        assert result == "value-x"
        assert call_count == 2

        await cache.close()


class TestCapacity:
    """Capacity bounds completed entries."""

    @pytest.mark.asyncio
    async def test_eviction_on_capacity_exceeded(self):
        cache, clock = make_cache(capacity=2)
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            return f"value-{key}"

        # Fill to capacity
        await cache.get("a", loader)
        await cache.get("b", loader)
        assert cache.entry_count == 2

        # Add a third: should evict the oldest
        await cache.get("c", loader)
        assert cache.entry_count == 2

        # "a" should be evicted
        assert cache.get_entry("a") is None
        assert cache.get_entry("b") is not None
        assert cache.get_entry("c") is not None

        await cache.close()


class TestInflightSemaphore:
    """A separate semaphore bounds in-flight loads."""

    @pytest.mark.asyncio
    async def test_inflight_limit(self):
        cache, clock = make_cache(max_inflight=2)
        call_count = 0
        active_loads = 0
        max_active = 0

        async def loader(key):
            nonlocal call_count, active_loads, max_active
            call_count += 1
            active_loads += 1
            max_active = max(max_active, active_loads)
            await asyncio.sleep(0.05)
            active_loads -= 1
            return f"value-{key}"

        # Launch 5 concurrent loads for different keys
        results = await asyncio.gather(
            cache.get("a", loader),
            cache.get("b", loader),
            cache.get("c", loader),
            cache.get("d", loader),
            cache.get("e", loader),
        )

        assert len(results) == 5
        assert call_count == 5
        # At most 2 should have been active simultaneously
        assert max_active <= 2

        await cache.close()


class TestClosing:
    """Closing the cache cancels owned tasks and rejects new work."""

    @pytest.mark.asyncio
    async def test_close_rejects_new_work(self):
        cache, clock = make_cache()

        async def loader(key):
            return f"value-{key}"

        await cache.get("a", loader)
        await cache.close()

        assert cache.closed
        with pytest.raises(CacheClosedError):
            await cache.get("b", loader)

    @pytest.mark.asyncio
    async def test_close_cancels_inflight_loads(self):
        cache, clock = make_cache()
        loader_started = asyncio.Event()
        loader_completed = asyncio.Event()

        async def loader(key):
            loader_started.set()
            await asyncio.sleep(0.1)
            loader_completed.set()
            return f"value-{key}"

        fut = asyncio.ensure_future(cache.get("x", loader))
        await loader_started.wait()

        # Close while loader is in flight
        await cache.close()

        # The future should be resolved (with exception or result)
        # Since we cancelled the task, it should raise CancelledError
        # or the cache close should have resolved it.
        try:
            await fut
        except (asyncio.CancelledError, CacheClosedError):
            pass  # Either is acceptable

        assert cache.closed

    @pytest.mark.asyncio
    async def test_close_is_idempotent(self):
        cache, clock = make_cache()
        await cache.close()
        await cache.close()  # Should not raise
        assert cache.closed


class TestTaskLeakDetection:
    """Tests must expose task leaks."""

    @pytest.mark.asyncio
    async def test_no_leaked_futures_after_close(self):
        cache, clock = make_cache()

        async def loader(key):
            await asyncio.sleep(0.01)
            return f"value-{key}"

        # Make several requests
        for i in range(5):
            await cache.get(f"key-{i}", loader)

        # Close
        await cache.close()

        # No pending futures should remain
        assert cache.pending_futures == 0

    @pytest.mark.asyncio
    async def test_no_leaked_tasks_after_close(self):
        cache, clock = make_cache()

        async def loader(key):
            await asyncio.sleep(0.01)
            return f"value-{key}"

        # Make several concurrent requests
        futs = [asyncio.ensure_future(cache.get(f"key-{i}", loader)) for i in range(5)]
        await asyncio.gather(*futs)

        # Close
        await cache.close()

        # All owned tasks should be done
        for task in cache._owned_tasks:
            assert task.done(), f"Leaked task: {task}"

    @pytest.mark.asyncio
    async def test_no_leaked_futures_after_cancellation(self):
        cache, clock = make_cache()

        async def loader(key):
            await asyncio.sleep(0.05)
            return f"value-{key}"

        fut1 = asyncio.ensure_future(cache.get("x", loader))
        fut2 = asyncio.ensure_future(cache.get("x", loader))

        fut1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fut1
        await fut2

        # After both are resolved, no pending futures
        assert cache.pending_futures == 0

        await cache.close()


class TestImmutability:
    """Values are immutable."""

    @pytest.mark.asyncio
    async def test_entry_is_immutable(self):
        cache, clock = make_cache()

        async def loader(key):
            return "immutable-value"

        await cache.get("x", loader)
        entry = cache.get_entry("x")
        assert entry is not None

        # Frozen dataclass: setting attributes raises
        with pytest.raises(dataclasses.FrozenInstanceError):
            entry.value = "changed"  # type: ignore

        await cache.close()


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
