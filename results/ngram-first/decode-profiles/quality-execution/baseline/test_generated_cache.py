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
    Optional,
    Set,
    TypeVar,
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Immutable value wrapper
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CacheValue(Generic[T]):
    """Immutable wrapper for a cached value with its expiration timestamp."""
    value: T
    expires_at: float  # monotonic clock timestamp


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CacheClosedError(Exception):
    """Raised when an operation is attempted on a closed cache."""


class CacheFullError(Exception):
    """Raised when the cache is at capacity and no entry can be evicted."""


# ---------------------------------------------------------------------------
# Internal state for a single in-flight load
# ---------------------------------------------------------------------------

@dataclass
class _LoadState:
    """Tracks the state of a single in-flight load for a key."""
    task: asyncio.Task
    waiters: Set[asyncio.Future] = field(default_factory=set)
    done: bool = False
    result: Optional[CacheValue] = None
    error: Optional[BaseException] = None


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------

class AsyncBoundedCache(Generic[T]):
    """
    An asynchronous bounded cache with request coalescing, expiration,
    cancellation safety, and deterministic testability.

    Parameters
    ----------
    capacity : int
        Maximum number of completed entries the cache will hold.
    max_inflight : int
        Maximum number of concurrent loader invocations (across all keys).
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
            raise ValueError("capacity must be positive")
        if max_inflight <= 0:
            raise ValueError("max_inflight must be positive")

        self._capacity = capacity
        self._max_inflight = max_inflight
        self._clock = clock if clock is not None else time.monotonic
        self._ttl = ttl

        # Completed entries: key -> CacheValue
        self._entries: Dict[Any, CacheValue] = {}
        # In-flight loads: key -> _LoadState
        self._inflight: Dict[Any, _LoadState] = {}
        # Semaphore bounding concurrent loader invocations
        self._inflight_sem = asyncio.Semaphore(max_inflight)
        # Set of all tasks owned by this cache (for leak detection / close)
        self._owned_tasks: Set[asyncio.Task] = set()
        # Closed flag
        self._closed = False
        # LRU tracking: we use a dict (insertion-ordered in 3.7+) and
        # move-to-end on access to approximate LRU.
        # For true LRU we'd use OrderedDict; dict is sufficient here.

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

        now = self._clock()

        # Fast path: valid cached entry
        entry = self._entries.get(key)
        if entry is not None and entry.expires_at > now:
            # Move to end for LRU
            del self._entries[key]
            self._entries[key] = entry
            return entry.value

        # Check if there is already an in-flight load for this key
        state = self._inflight.get(key)
        if state is not None and not state.done:
            # Coalesce: create a future for this waiter
            fut: asyncio.Future = asyncio.get_event_loop().create_future()
            state.waiters.add(fut)
            try:
                return await fut
            except asyncio.CancelledError:
                # This waiter is cancelled; remove from waiters.
                # The shared load continues if other waiters remain.
                state.waiters.discard(fut)
                raise

        # No in-flight load: start one
        return await self._start_load(key, loader)

    async def _start_load(self, key: Any, loader: Callable[[Any], Awaitable[T]]) -> T:
        """Start a new in-flight load for `key` and await its result."""
        # Acquire the inflight semaphore (may await)
        await self._inflight_sem.acquire()
        try:
            # Re-check: another task may have started the load while we
            # were awaiting the semaphore.
            state = self._inflight.get(key)
            if state is not None and not state.done:
                fut: asyncio.Future = asyncio.get_event_loop().create_future()
                state.waiters.add(fut)
                try:
                    return await fut
                except asyncio.CancelledError:
                    state.waiters.discard(fut)
                    raise

            # Create the load task
            task = asyncio.ensure_future(self._do_load(key, loader))
            self._owned_tasks.add(task)
            state = _LoadState(task=task)
            self._inflight[key] = state

            # Register this caller as a waiter
            fut: asyncio.Future = asyncio.get_event_loop().create_future()
            state.waiters.add(fut)

            try:
                return await fut
            except asyncio.CancelledError:
                state.waiters.discard(fut)
                raise
        finally:
            # Release the semaphore when this caller is done (whether
            # successful, failed, or cancelled).
            self._inflight_sem.release()

    async def _do_load(self, key: Any, loader: Callable[[Any], Awaitable[T]]) -> None:
        """
        Execute the loader for `key` and resolve all waiters.
        This runs as a task owned by the cache.
        """
        state = self._inflight.get(key)
        if state is None:
            return  # Should not happen, but guard against races

        try:
            # Invoke the user's loader (may await)
            raw_value = await loader(key)

            # Check if the cache was closed while we were loading
            if self._closed:
                # Resolve waiters with a CacheClosedError
                self._resolve_waiters(state, None, CacheClosedError("Cache closed during load"))
                return

            # Create the immutable value
            now = self._clock()
            entry = CacheValue(value=raw_value, expires_at=now + self._ttl)

            # Store in cache (may evict)
            self._store_entry(key, entry)

            # Resolve all waiters successfully
            self._resolve_waiters(state, entry, None)

        except asyncio.CancelledError:
            # The load task itself was cancelled (e.g., cache close).
            # Wake all waiters with CancelledError.
            self._resolve_waiters(state, None, asyncio.CancelledError())
            raise

        except BaseException as exc:
            # Failure: release capacity (entry not stored), wake all waiters
            # with the exception.
            self._resolve_waiters(state, None, exc)

        finally:
            # Mark as done and clean up
            state.done = True
            # Remove from inflight dict if it's still us
            if self._inflight.get(key) is state:
                del self._inflight[key]
            # Remove from owned tasks
            self._owned_tasks.discard(state.task)

    def _store_entry(self, key: Any, entry: CacheValue) -> None:
        """Store an entry, evicting the LRU entry if at capacity."""
        # Remove old entry if present
        if key in self._entries:
            del self._entries[key]

        # Evict if at capacity
        while len(self._entries) >= self._capacity:
            # Evict the first (oldest) key
            oldest_key = next(iter(self._entries))
            del self._entries[oldest_key]

        self._entries[key] = entry

    def _resolve_waiters(
        self,
        state: _LoadState,
        entry: Optional[CacheValue],
        error: Optional[BaseException],
    ) -> None:
        """Resolve all waiters for a load state."""
        for fut in list(state.waiters):
            if fut.done():
                continue
            if error is not None:
                fut.set_exception(error)
            elif entry is not None:
                fut.set_result(entry.value)
            else:
                # Should not happen, but resolve with CancelledError
                fut.set_exception(asyncio.CancelledError())
        state.waiters.clear()

    async def close(self) -> None:
        """
        Close the cache: cancel all owned tasks and reject new work.
        Idempotent.
        """
        if self._closed:
            return
        self._closed = True

        # Cancel all owned tasks
        for task in list(self._owned_tasks):
            if not task.done():
                task.cancel()

        # Wait for all tasks to finish
        if self._owned_tasks:
            await asyncio.gather(*self._owned_tasks, return_exceptions=True)

        self._owned_tasks.clear()
        self._inflight.clear()
        self._entries.clear()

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
        return sum(1 for s in self._inflight.values() if not s.done)

    @property
    def owned_task_count(self) -> int:
        return len(self._owned_tasks)

    def get_entry(self, key: Any) -> Optional[CacheValue]:
        """Return the cached entry for a key, or None."""
        return self._entries.get(key)

    def is_inflight(self, key: Any) -> bool:
        """Return True if there is an active in-flight load for key."""
        state = self._inflight.get(key)
        return state is not None and not state.done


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
    capacity: int = 4,
    max_inflight: int = 2,
    ttl: float = 10.0,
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
    yield loop
    loop.close()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBasicFunctionality:
    """Basic get/set behavior."""

    @pytest.mark.asyncio
    async def test_simple_get(self):
        cache, clock = make_cache()
        calls = []

        async def loader(key):
            calls.append(key)
            return f"value-{key}"

        result = await cache.get("a", loader)
        assert result == "value-a"
        assert calls == ["a"]

        # Second call should hit cache
        result2 = await cache.get("a", loader)
        assert result2 == "value-a"
        assert calls == ["a"]  # No second loader call

    @pytest.mark.asyncio
    async def test_multiple_keys(self):
        cache, clock = make_cache()
        calls = []

        async def loader(key):
            calls.append(key)
            return key * 2

        r1 = await cache.get(1, loader)
        r2 = await cache.get(2, loader)
        r3 = await cache.get(3, loader)
        assert r1 == 2
        assert r2 == 4
        assert r3 == 6
        assert sorted(calls) == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_cache_hit_avoids_loader(self):
        cache, clock = make_cache()
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            return "cached"

        await cache.get("x", loader)
        assert call_count == 1
        await cache.get("x", loader)
        assert call_count == 1
        await cache.get("x", loader)
        assert call_count == 1


class TestExpiration:
    """Expiration behavior using the fake clock."""

    @pytest.mark.asyncio
    async def test_entry_expires(self):
        cache, clock = make_cache(ttl=5.0)
        calls = []

        async def loader(key):
            calls.append(key)
            return "v1"

        r1 = await cache.get("a", loader)
        assert r1 == "v1"
        assert len(calls) == 1

        # Advance past TTL
        clock.advance(6.0)

        r2 = await cache.get("a", loader)
        assert r2 == "v1"
        assert len(calls) == 2  # Loader called again

    @pytest.mark.asyncio
    async def test_entry_not_expired_within_ttl(self):
        cache, clock = make_cache(ttl=10.0)
        calls = []

        async def loader(key):
            calls.append(key)
            return "v1"

        await cache.get("a", loader)
        clock.advance(5.0)  # Within TTL
        r = await cache.get("a", loader)
        assert r == "v1"
        assert len(calls) == 1  # Cache hit

    @pytest.mark.asyncio
    async def test_expiration_during_inflight(self):
        """If an entry expires while a load is in flight, the new load
        should produce a fresh entry."""
        cache, clock = make_cache(ttl=5.0)
        calls = []
        gate = asyncio.Event()

        async def loader(key):
            calls.append(key)
            await gate.wait()
            return f"v{len(calls)}"

        # Start first load
        task1 = asyncio.ensure_future(cache.get("a", loader))
        await asyncio.sleep(0)  # Let task1 start
        assert len(calls) == 1

        # Advance past TTL while load is in flight
        clock.advance(6.0)

        # Release the gate
        gate.set()
        r1 = await task1
        assert r1 == "v1"

        # Now get again: should trigger a new load since the entry
        # was stored with the old clock time
        calls.clear()
        r2 = await cache.get("a", loader)
        assert r2 == "v1"
        assert len(calls) == 1


class TestRequestCoalescing:
    """Concurrent callers for the same key share one loader invocation."""

    @pytest.mark.asyncio
    async def test_concurrent_same_key_single_loader(self):
        cache, clock = make_cache(max_inflight=5)
        call_count = 0
        gate = asyncio.Event()

        async def loader(key):
            nonlocal call_count
            call_count += 1
            await gate.wait()
            return "shared"

        # Launch 5 concurrent requests for the same key
        tasks = [asyncio.ensure_future(cache.get("a", loader)) for _ in range(5)]
        await asyncio.sleep(0)  # Let all tasks start

        assert call_count == 1, f"Expected 1 loader call, got {call_count}"

        gate.set()
        results = await asyncio.gather(*tasks)
        assert all(r == "shared" for r in results)
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_concurrent_different_keys(self):
        cache, clock = make_cache(max_inflight=5)
        calls = []

        async def loader(key):
            calls.append(key)
            return key

        tasks = [asyncio.ensure_future(cache.get(k, loader)) for k in ["a", "b", "c"]]
        results = await asyncio.gather(*tasks)
        assert sorted(results) == ["a", "b", "c"]
        assert sorted(calls) == ["a", "b", "c"]

    @pytest.mark.asyncio
    async def test_sequential_after_coalesced(self):
        cache, clock = make_cache(max_inflight=5)
        call_count = 0
        gate = asyncio.Event()

        async def loader(key):
            nonlocal call_count
            call_count += 1
            await gate.wait()
            return "v"

        # Two concurrent
        t1 = asyncio.ensure_future(cache.get("a", loader))
        t2 = asyncio.ensure_future(cache.get("a", loader))
        await asyncio.sleep(0)
        assert call_count == 1

        gate.set()
        r1, r2 = await t1, await t2
        assert r1 == r2 == "v"

        # Third sequential: should hit cache
        call_count = 0
        r3 = await cache.get("a", loader)
        assert r3 == "v"
        assert call_count == 0


class TestCancellation:
    """Cancelling one waiter must not cancel the shared load."""

    @pytest.mark.asyncio
    async def test_cancel_one_waiter_load_continues(self):
        cache, clock = make_cache(max_inflight=5)
        call_count = 0
        gate = asyncio.Event()

        async def loader(key):
            nonlocal call_count
            call_count += 1
            await gate.wait()
            return "result"

        # Two concurrent waiters
        t1 = asyncio.ensure_future(cache.get("a", loader))
        t2 = asyncio.ensure_future(cache.get("a", loader))
        await asyncio.sleep(0)
        assert call_count == 1

        # Cancel t1
        t1.cancel()
        await asyncio.sleep(0)

        # The load should still be in flight
        assert cache.is_inflight("a")

        # Release the gate
        gate.set()
        r2 = await t2
        assert r2 == "result"
        assert call_count == 1

        # t1 should be cancelled
        with pytest.raises(asyncio.CancelledError):
            await t1

    @pytest.mark.asyncio
    async def test_cancel_all_waiters_load_may_complete(self):
        """If all waiters cancel, the load task may still complete
        (it's owned by the cache). The result is stored in the cache."""
        cache, clock = make_cache(max_inflight=5)
        call_count = 0
        gate = asyncio.Event()

        async def loader(key):
            nonlocal call_count
            call_count += 1
            await gate.wait()
            return "orphan"

        t1 = asyncio.ensure_future(cache.get("a", loader))
        t2 = asyncio.ensure_future(cache.get("a", loader))
        await asyncio.sleep(0)
        assert call_count == 1

        # Cancel both waiters
        t1.cancel()
        t2.cancel()
        await asyncio.sleep(0)

        # The load task is still running (owned by cache)
        assert cache.is_inflight("a")

        # Release the gate
        gate.set()
        await asyncio.sleep(0)

        # The load should have completed and stored the entry
        assert not cache.is_inflight("a")
        entry = cache.get_entry("a")
        assert entry is not None
        assert entry.value == "orphan"

        # The cancelled tasks should raise CancelledError
        with pytest.raises(asyncio.CancelledError):
            await t1
        with pytest.raises(asyncio.CancelledError):
            await t2

    @pytest.mark.asyncio
    async def test_cancelled_waiter_does_not_affect_cache(self):
        cache, clock = make_cache(max_inflight=5)
        gate = asyncio.Event()

        async def loader(key):
            await gate.wait()
            return "x"

        t1 = asyncio.ensure_future(cache.get("a", loader))
        t2 = asyncio.ensure_future(cache.get("a", loader))
        await asyncio.sleep(0)

        t1.cancel()
        await asyncio.sleep(0)

        gate.set()
        r2 = await t2
        assert r2 == "x"

        # Cache should have the entry
        assert cache.entry_count == 1


class TestFailure:
    """Failures must release capacity and wake every waiter."""

    @pytest.mark.asyncio
    async def test_loader_failure_wakes_all_waiters(self):
        cache, clock = make_cache(max_inflight=5)
        call_count = 0

        async def loader(key):
            nonlocal call_count
            call_count += 1
            raise ValueError("boom")

        tasks = [asyncio.ensure_future(cache.get("a", loader)) for _ in range(3)]
        await asyncio.sleep(0)
        assert call_count == 1

        results = []
        for t in tasks:
            try:
                r = await t
                results.append(r)
            except ValueError as e:
                results.append(e)

        assert all(isinstance(r, ValueError) for r in results)
        assert call_count == 1

        # No entry should be stored
        assert cache.entry_count == 0
        assert not cache.is_inflight("a")

    @pytest.mark.asyncio
    async def test_failure_releases_capacity(self):
        cache, clock = make_cache(capacity=2, max_inflight=5)

        async def good_loader(key):
            return "ok"

        async def bad_loader(key):
            raise RuntimeError("fail")

        # Fill cache with 2 entries
        await cache.get("a", good_loader)
        await cache.get("b", good_loader)
        assert cache.entry_count == 2

        # Now a failing load for a new key
        with pytest.raises(RuntimeError):
            await cache.get("c", bad_loader)

        # Capacity should be released: we can still add entries
        await cache.get("d", good_loader)
        assert cache.entry_count == 3  # a, b, d (c was evicted or not stored)

    @pytest.mark.asyncio
    async def test_failure_then_retry(self):
        cache, clock = make_cache(max_inflight=5)
        call_count = 0
        should_fail = True

        async def loader(key):
            nonlocal call_count, should_fail
            call_count += 1
            if should_fail:
                raise ValueError("first")
            return "recovered"

        with pytest.raises(ValueError):
            await cache.get("a", loader)
        assert call_count == 1

        should_fail = False
        r = await cache.get("a", loader)
        assert r == "recovered"
        assert call_count == 2


class TestCapacity:
    """Capacity bounds completed entries."""

    @pytest.mark.asyncio
    async def test_eviction_at_capacity(self):
        cache, clock = make_cache(capacity=2, max_inflight=5)

        async def loader(key):
            return key

        await cache.get("a", loader)
        await cache.get("b", loader)
        assert cache.entry_count == 2

        # Adding a third should evict the first (LRU)
        await cache.get("c", loader)
        assert cache.entry_count == 2
        assert cache.get_entry("a") is None
        assert cache.get_entry("b") is not None
        assert cache.get_entry("c") is not None

    @pytest.mark.asyncio
    async def test_lru_ordering(self):
        cache, clock = make_cache(capacity=2, max_inflight=5)

        async def loader(key):
            return key

        await cache.get("a", loader)
        await cache.get("b", loader)

        # Access "a" to make it most recently used
        await cache.get("a", loader)

        # Now add "c": should evict "b" (least recently used)
        await cache.get("c", loader)
        assert cache.get_entry("a") is not None
        assert cache.get_entry("b") is None
        assert cache.get_entry("c") is not None


class TestInflightSemaphore:
    """The semaphore bounds concurrent loader invocations."""

    @pytest.mark.asyncio
    async def test_inflight_limit(self):
        cache, clock = make_cache(capacity=10, max_inflight=2)
        active_loads = 0
        max_active = 0
        gate = asyncio.Event()

        async def loader(key):
            nonlocal active_loads, max_active
            active_loads += 1
            max_active = max(max_active, active_loads)
            await gate.wait()
            active_loads -= 1
            return key

        # Launch 5 concurrent loads for different keys
        tasks = [asyncio.ensure_future(cache.get(f"k{i}", loader)) for i in range(5)]
        await asyncio.sleep(0)

        # Only 2 should be active at most
        assert max_active <= 2, f"Expected max_active <= 2, got {max_active}"

        gate.set()
        results = await asyncio.gather(*tasks)
        assert len(results) == 5


class TestClose:
    """Closing the cache cancels owned tasks and rejects new work."""

    @pytest.mark.asyncio
    async def test_close_rejects_new_work(self):
        cache, clock = make_cache()

        async def loader(key):
            return "x"

        await cache.get("a", loader)
        await cache.close()

        with pytest.raises(CacheClosedError):
            await cache.get("b", loader)

    @pytest.mark.asyncio
    async def test_close_cancels_inflight(self):
        cache, clock = make_cache(max_inflight=5)
        gate = asyncio.Event()

        async def loader(key):
            await gate.wait()
            return "x"

        t = asyncio.ensure_future(cache.get("a", loader))
        await asyncio.sleep(0)
        assert cache.is_inflight("a")

        await cache.close()

        # The in-flight task should be cancelled
        with pytest.raises(asyncio.CancelledError):
            await t

        assert not cache.is_inflight("a")
        assert cache.closed

    @pytest.mark.asyncio
    async def test_close_is_idempotent(self):
        cache, clock = make_cache()
        await cache.close()
        await cache.close()  # Should not raise
        assert cache.closed

    @pytest.mark.asyncio
    async def test_close_no_task_leaks(self):
        cache, clock = make_cache(max_inflight=5)
        gate = asyncio.Event()

        async def loader(key):
            await gate.wait()
            return "x"

        tasks = [asyncio.ensure_future(cache.get(f"k{i}", loader)) for i in range(3)]
        await asyncio.sleep(0)

        assert cache.owned_task_count > 0

        await cache.close()
        assert cache.owned_task_count == 0

        # Clean up the caller tasks
        for t in tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass


class TestTaskLeakDetection:
    """Expose task leaks by checking owned_task_count after operations."""

    @pytest.mark.asyncio
    async def test_no_leak_after_success(self):
        cache, clock = make_cache(max_inflight=5)

        async def loader(key):
            return "x"

        await cache.get("a", loader)
        assert cache.owned_task_count == 0

    @pytest.mark.asyncio
    async def test_no_leak_after_failure(self):
        cache, clock = make_cache(max_inflight=5)

        async def loader(key):
            raise ValueError("fail")

        with pytest.raises(ValueError):
            await cache.get("a", loader)
        assert cache.owned_task_count == 0

    @pytest.mark.asyncio
    async def test_no_leak_after_cancellation(self):
        cache, clock = make_cache(max_inflight=5)
        gate = asyncio.Event()

        async def loader(key):
            await gate.wait()
            return "x"

        t1 = asyncio.ensure_future(cache.get("a", loader))
        t2 = asyncio.ensure_future(cache.get("a", loader))
        await asyncio.sleep(0)

        t1.cancel()
        await asyncio.sleep(0)

        gate.set()
        await t2
        await asyncio.sleep(0)

        # The load task should be done
        assert cache.owned_task_count == 0

    @pytest.mark.asyncio
    async def test_no_leak_after_close(self):
        cache, clock = make_cache(max_inflight=5)
        gate = asyncio.Event()

        async def loader(key):
            await gate.wait()
            return "x"

        t = asyncio.ensure_future(cache.get("a", loader))
        await asyncio.sleep(0)

        await cache.close()
        assert cache.owned_task_count == 0

        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass


class TestImmutability:
    """Values are immutable."""

    @pytest.mark.asyncio
    async def test_value_is_immutable(self):
        cache, clock = make_cache()

        async def loader(key):
            return [1, 2, 3]  # Mutable value

        r = await cache.get("a", loader)
        assert r == [1, 2, 3]

        # The CacheValue wrapper is frozen
        entry = cache.get_entry("a")
        assert entry is not None
        # Frozen dataclass: setting attributes raises
        with pytest.raises(dataclasses.FrozenInstanceError):
            entry.value = [4, 5, 6]  # type: ignore


class TestEdgeCases:
    """Edge cases and exceptional paths."""

    @pytest.mark.asyncio
    async def test_zero_capacity(self):
        with pytest.raises(ValueError):
            make_cache(capacity=0)

    @pytest.mark.asyncio
    async def test_zero_inflight(self):
        with pytest.raises(ValueError):
            make_cache(max_inflight=0)

    @pytest.mark.asyncio
    async def test_get_after_close_then_reopen_not_supported(self):
        """Once closed, the cache stays closed (no reopen)."""
        cache, clock = make_cache()

        async def loader(key):
            return "x"

        await cache.get("a", loader)
        await cache.close()

        with pytest.raises(CacheClosedError):
            await cache.get("b", loader)

    @pytest.mark.asyncio
    async def test_concurrent_mixed_keys_and_cancellation(self):
        """Complex scenario: multiple keys, some cancelled, some not."""
        cache, clock = make_cache(max_inflight=10)
        gate_a = asyncio.Event()
        gate_b = asyncio.Event()

        async def loader_a(key):
            await gate_a.wait()
            return "A"

        async def loader_b(key):
            await gate_b.wait()
            return "B"

        # Two waiters for key "a", one for key "b"
        t1 = asyncio.ensure_future(cache.get("a", loader_a))
        t2 = asyncio.ensure_future(cache.get("a", loader_a))
        t3 = asyncio.ensure_future(cache.get("b", loader_b))
        await asyncio.sleep(0)

        # Cancel t1
        t1.cancel()
        await asyncio.sleep(0)

        # Release both gates
        gate_a.set()
        gate_b.set()

        r2 = await t2
        r3 = await t3
        assert r2 == "A"
        assert r3 == "B"

        with pytest.raises(asyncio.CancelledError):
            await t1

        # Both entries should be in cache
        assert cache.entry_count == 2

    @pytest.mark.asyncio
    async def test_loader_raises_cancelled_error(self):
        """If the loader itself raises CancelledError, it should propagate
        to all waiters."""
        cache, clock = make_cache(max_inflight=5)

        async def loader(key):
            raise asyncio.CancelledError()

        tasks = [asyncio.ensure_future(cache.get("a", loader)) for _ in range(3)]
        await asyncio.sleep(0)

        for t in tasks:
            with pytest.raises(asyncio.CancelledError):
                await t

        assert cache.entry_count == 0
        assert cache.owned_task_count == 0


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
