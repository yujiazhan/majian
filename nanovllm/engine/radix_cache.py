"""RadixTree KV Cache Manager with Leaf-First LRU Eviction and Async L2 CPU Pinned Offload.

Key properties:
1. Supports arbitrary block sizes (16, 32, 64, 128, 256) for fine-grained prefix sharing.
2. Leaf-first LRU eviction preserves hot shared prefixes (system prompts, shared code files)
   closer to the root rather than evicting them indiscriminately.
3. Optional L2 Host Pinned Memory offload pool with dedicated CUDA Copy Stream and per-block
   CUDA Event synchronization (zero CPU blocking, data-race-free overlap with GPU compute).
4. Fully compatible with the legacy BlockManager interface plus live cache telemetry.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import numpy as np
import torch
import xxhash

from nanovllm.engine.sequence import Sequence


@dataclass
class RadixNode:
    block_hash: int
    token_ids: tuple[int, ...]
    parent: RadixNode | None = None
    children: dict[int, RadixNode] = field(default_factory=dict)
    gpu_block_id: int = -1
    cpu_block_id: int = -1
    ref_count: int = 0
    last_access: int = 0
    # Count of children currently resident on GPU (determines whether this node is a GPU leaf)
    gpu_children: int = 0
    # Count of children currently resident in CPU L2 (determines whether this node is a CPU leaf)
    cpu_children: int = 0

    def is_gpu_evictable(self) -> bool:
        return self.gpu_block_id != -1 and self.ref_count == 0 and self.gpu_children == 0

    def is_cpu_evictable(self) -> bool:
        return (
            self.cpu_block_id != -1
            and self.gpu_block_id == -1
            and self.ref_count == 0
            and self.cpu_children == 0
        )


class KVOffloadManager:
    """Manages L2 Host Pinned Memory KV cache pool and async DMA transfers."""

    def __init__(
        self,
        gpu_kv_cache: torch.Tensor,
        num_cpu_blocks: int,
        gpu_kv_scales: torch.Tensor | None = None,
    ):
        # gpu_kv_cache: [2, num_layers, num_gpu_blocks, block_size, num_kv_heads, head_dim]
        self.gpu_kv = gpu_kv_cache
        self.gpu_scales = gpu_kv_scales
        self.num_cpu_blocks = num_cpu_blocks
        self.num_layers = gpu_kv_cache.size(1)
        self.copy_stream = torch.cuda.Stream(device=gpu_kv_cache.device)
        self.free_cpu_blocks: deque[int] = deque(range(num_cpu_blocks))
        # Per-GPU-block pending transfer completion event (D2H or H2D)
        self.gpu_block_events: dict[int, torch.cuda.Event] = {}
        # Per-CPU-block pending D2H completion event (ensures H2D doesn't read stale CPU slot)
        self.cpu_block_events: dict[int, torch.cuda.Event] = {}

        if num_cpu_blocks > 0:
            # Allocate pinned host memory: [num_cpu_blocks, 2, num_layers, block_size, num_kv_heads, head_dim]
            shape = (
                num_cpu_blocks,
                gpu_kv_cache.size(0),
                gpu_kv_cache.size(1),
                gpu_kv_cache.size(3),
                gpu_kv_cache.size(4),
                gpu_kv_cache.size(5),
            )
            self.cpu_kv = torch.empty(shape, dtype=gpu_kv_cache.dtype, device="cpu", pin_memory=True)
            if gpu_kv_scales is not None:
                s_shape = (
                    num_cpu_blocks,
                    gpu_kv_scales.size(0),
                    gpu_kv_scales.size(1),
                    gpu_kv_scales.size(3),
                    gpu_kv_scales.size(4),
                )
                self.cpu_scales = torch.empty(
                    s_shape, dtype=gpu_kv_scales.dtype, device="cpu", pin_memory=True
                )
            else:
                self.cpu_scales = None
        else:
            self.cpu_kv = None
            self.cpu_scales = None

        # Telemetry
        self.d2h_blocks = 0
        self.h2d_blocks = 0

    def offload_block_async(self, gpu_block_id: int, cpu_block_id: int):
        """Asynchronously copy a GPU KV block to CPU pinned memory on copy_stream."""
        if not 0 <= cpu_block_id < self.num_cpu_blocks or not 0 <= gpu_block_id < self.gpu_kv.size(2):
            raise IndexError(f"Invalid DMA slots CPU={cpu_block_id}, GPU={gpu_block_id}")
        compute_stream = torch.cuda.current_stream(self.gpu_kv.device)
        self.copy_stream.wait_stream(compute_stream)
        with torch.cuda.stream(self.copy_stream):
            for layer in range(self.num_layers):
                self.cpu_kv[cpu_block_id, 0, layer].copy_(
                    self.gpu_kv[0, layer, gpu_block_id], non_blocking=True
                )
                self.cpu_kv[cpu_block_id, 1, layer].copy_(
                    self.gpu_kv[1, layer, gpu_block_id], non_blocking=True
                )
                if self.gpu_scales is not None and self.cpu_scales is not None:
                    self.cpu_scales[cpu_block_id, 0, layer].copy_(
                        self.gpu_scales[0, layer, gpu_block_id], non_blocking=True
                    )
                    self.cpu_scales[cpu_block_id, 1, layer].copy_(
                        self.gpu_scales[1, layer, gpu_block_id], non_blocking=True
                    )
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        self.gpu_block_events[gpu_block_id] = ev
        self.cpu_block_events[cpu_block_id] = ev
        self.d2h_blocks += 1

    def prefetch_block_async(self, cpu_block_id: int, gpu_block_id: int):
        """Asynchronously copy a CPU pinned KV block back into a GPU block on copy_stream."""
        prev_cpu_ev = self.cpu_block_events.get(cpu_block_id)
        if prev_cpu_ev is not None:
            self.copy_stream.wait_event(prev_cpu_ev)
        prev_gpu_ev = self.gpu_block_events.get(gpu_block_id)
        if prev_gpu_ev is not None:
            self.copy_stream.wait_event(prev_gpu_ev)
        if not 0 <= cpu_block_id < self.num_cpu_blocks or not 0 <= gpu_block_id < self.gpu_kv.size(2):
            raise IndexError(f"Invalid DMA slots CPU={cpu_block_id}, GPU={gpu_block_id}")
        compute_stream = torch.cuda.current_stream(self.gpu_kv.device)
        self.copy_stream.wait_stream(compute_stream)
        with torch.cuda.stream(self.copy_stream):
            for layer in range(self.num_layers):
                self.gpu_kv[0, layer, gpu_block_id].copy_(
                    self.cpu_kv[cpu_block_id, 0, layer], non_blocking=True
                )
                self.gpu_kv[1, layer, gpu_block_id].copy_(
                    self.cpu_kv[cpu_block_id, 1, layer], non_blocking=True
                )
                if self.gpu_scales is not None and self.cpu_scales is not None:
                    self.gpu_scales[0, layer, gpu_block_id].copy_(
                        self.cpu_scales[cpu_block_id, 0, layer], non_blocking=True
                    )
                    self.gpu_scales[1, layer, gpu_block_id].copy_(
                        self.cpu_scales[cpu_block_id, 1, layer], non_blocking=True
                    )
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        self.gpu_block_events[gpu_block_id] = ev
        self.h2d_blocks += 1

    def sync_pending_for_compute(self):
        """Ensure GPU compute stream waits for any pending DMA events (non-blocking on CPU)."""
        if not self.gpu_block_events:
            return
        compute_stream = torch.cuda.current_stream(self.gpu_kv.device)
        compute_stream.wait_stream(self.copy_stream)
        # Clean up completed events to keep dict tiny
        done = [bid for bid, ev in self.gpu_block_events.items() if ev.query()]
        for bid in done:
            del self.gpu_block_events[bid]


class RadixBlockManager:
    """RadixTree-backed paged KV block manager with optional L2 CPU Pinned Offload."""

    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.events: list[tuple[bool, int]] | None = None
        self.offload: KVOffloadManager | None = None

        self.root = RadixNode(block_hash=-1, token_ids=())
        # Physical GPU block ownership: block_id -> RadixNode (if hashed/cached) or None (unhashed active)
        self.gpu_block_to_node: list[RadixNode | None] = [None] * num_blocks
        # Ref counts for ALL active GPU blocks (including unhashed tail blocks)
        self.gpu_ref_counts: list[int] = [0] * num_blocks
        # Truly free (uncached) GPU blocks
        self.unused_gpu_blocks: deque[int] = deque(range(num_blocks))
        # Cached GPU blocks that are currently unreferenced (evictable via RadixTree leaf LRU)
        self.cached_free_gpu_blocks: set[int] = set()
        # Active (ref_count > 0) GPU blocks
        self.used_block_ids: set[int] = set()

        # Min-heaps of (last_access, tie_breaker, node) for leaf-first LRU eviction
        self._clock = 0
        self._gpu_evict_heap: list[tuple[int, int, RadixNode]] = []
        self._cpu_evict_heap: list[tuple[int, int, RadixNode]] = []
        self._heap_seq = 0

        # Compatibility mirror for routing tests / inspection
        self.hash_to_block_id: dict[int, int] = {}

        # Telemetry
        self.stats = {
            "prompt_blocks_total": 0,
            "gpu_prefix_hits": 0,
            "cpu_offload_hits": 0,
            "gpu_evictions": 0,
            "cpu_evictions": 0,
        }

    def attach_offload(self, offload: KVOffloadManager):
        self.offload = offload

    @property
    def num_free_gpu_blocks(self) -> int:
        return len(self.unused_gpu_blocks) + len(self.cached_free_gpu_blocks)

    @property
    def free_block_ids(self):
        # Compatibility property: exposes total reclaimable block count via len()
        return _FreeCountView(self)

    @classmethod
    def compute_hash(cls, token_ids: list[int] | tuple[int, ...], prefix: int = -1) -> int:
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.asarray(token_ids, dtype=np.int64).tobytes())
        return h.intdigest()

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _push_gpu_evictable(self, node: RadixNode):
        if node is not self.root and node.is_gpu_evictable():
            self._heap_seq += 1
            heapq.heappush(self._gpu_evict_heap, (node.last_access, self._heap_seq, node))

    def _push_cpu_evictable(self, node: RadixNode):
        if node is not self.root and node.is_cpu_evictable():
            self._heap_seq += 1
            heapq.heappush(self._cpu_evict_heap, (node.last_access, self._heap_seq, node))

    def _evict_one_cpu_block(self) -> int:
        assert self.offload is not None
        if self.offload.free_cpu_blocks:
            return self.offload.free_cpu_blocks.popleft()
        while self._cpu_evict_heap:
            ts, _, node = heapq.heappop(self._cpu_evict_heap)
            if not node.is_cpu_evictable() or node.last_access != ts:
                continue
            cpu_id = node.cpu_block_id
            node.cpu_block_id = -1
            parent = node.parent
            if parent is not None:
                parent.cpu_children -= 1
                if not node.children and node.gpu_block_id == -1:
                    parent.children.pop(node.block_hash, None)
                self._push_cpu_evictable(parent)
            self.stats["cpu_evictions"] += 1
            return cpu_id
        return -1

    def _evict_one_gpu_block(self) -> int:
        while self._gpu_evict_heap:
            ts, _, node = heapq.heappop(self._gpu_evict_heap)
            if not node.is_gpu_evictable() or node.last_access != ts:
                continue
            bid = node.gpu_block_id
            self.cached_free_gpu_blocks.discard(bid)
            self.gpu_block_to_node[bid] = None
            if self.hash_to_block_id.get(node.block_hash) == bid:
                del self.hash_to_block_id[node.block_hash]
                if self.events is not None:
                    self.events.append((False, node.block_hash))

            # Optional L2 CPU Pinned Offload before releasing GPU block
            if self.offload is not None and self.offload.num_cpu_blocks > 0:
                if node.cpu_block_id == -1:
                    cpu_id = self._evict_one_cpu_block()
                    if cpu_id != -1:
                        node.cpu_block_id = cpu_id
                        if node.parent is not None:
                            node.parent.cpu_children += 1
                        self.offload.offload_block_async(bid, cpu_id)
                node.gpu_block_id = -1
                if node.parent is not None:
                    node.parent.gpu_children -= 1
                    self._push_gpu_evictable(node.parent)
                if node.cpu_block_id != -1:
                    self._push_cpu_evictable(node)
                elif not node.children and node.parent is not None:
                    node.parent.children.pop(node.block_hash, None)
            else:
                node.gpu_block_id = -1
                parent = node.parent
                if parent is not None:
                    parent.gpu_children -= 1
                    if not node.children:
                        parent.children.pop(node.block_hash, None)
                    self._push_gpu_evictable(parent)

            self.stats["gpu_evictions"] += 1
            return bid
        raise RuntimeError("No evictable GPU blocks available despite positive free count")

    def _allocate_fresh_gpu_block(self) -> int:
        if self.unused_gpu_blocks:
            bid = self.unused_gpu_blocks.popleft()
        else:
            bid = self._evict_one_gpu_block()
        assert self.gpu_ref_counts[bid] == 0
        self.gpu_ref_counts[bid] = 1
        self.gpu_block_to_node[bid] = None
        self.used_block_ids.add(bid)
        return bid

    def _pin_gpu_node(self, node: RadixNode) -> int:
        bid = node.gpu_block_id
        assert bid != -1
        node.last_access = self._tick()
        node.ref_count += 1
        if self.gpu_ref_counts[bid] == 0:
            self.cached_free_gpu_blocks.discard(bid)
            self.used_block_ids.add(bid)
        self.gpu_ref_counts[bid] += 1
        return bid

    def _match_radix(self, seq: Sequence) -> tuple[list[RadixNode], list[RadixNode]]:
        """Walk the RadixTree matching full blocks [0 .. num_blocks - 2].

        Returns (gpu_matched_nodes, cpu_matched_nodes).
        """
        gpu_nodes: list[RadixNode] = []
        cpu_nodes: list[RadixNode] = []
        cur = self.root
        h = -1
        in_cpu_tier = False
        for i in range(seq.num_blocks - 1):
            toks = tuple(seq.block(i))
            h = self.compute_hash(toks, h)
            child = cur.children.get(h)
            if child is None or child.token_ids != toks:
                break
            if not in_cpu_tier and child.gpu_block_id != -1:
                gpu_nodes.append(child)
            elif child.cpu_block_id != -1 and self.offload is not None:
                in_cpu_tier = True
                cpu_nodes.append(child)
            else:
                break
            cur = child
        return gpu_nodes, cpu_nodes

    def can_allocate(self, seq: Sequence) -> int:
        """Return number of reusable cached blocks (GPU + L2 CPU), or -1 if insufficient GPU VRAM."""
        gpu_nodes, cpu_nodes = self._match_radix(seq)
        # GPU nodes already active (ref_count > 0) need 0 free blocks;
        # GPU nodes currently in cached_free_gpu_blocks consume 1 from free pool when pinned;
        # CPU nodes + uncached tail blocks each need 1 GPU block from free pool.
        reused_active = sum(1 for n in gpu_nodes if self.gpu_ref_counts[n.gpu_block_id] > 0)
        needed_from_free = seq.num_blocks - reused_active
        if self.num_free_gpu_blocks < needed_from_free:
            return -1
        return len(gpu_nodes) + len(cpu_nodes)

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        gpu_nodes, cpu_nodes = self._match_radix(seq)
        total_matched = len(gpu_nodes) + len(cpu_nodes)
        use_total = min(num_cached_blocks, total_matched)
        use_gpu = min(use_total, len(gpu_nodes))
        use_cpu = max(0, use_total - use_gpu)

        self.stats["prompt_blocks_total"] += max(0, seq.num_blocks - 1)
        self.stats["gpu_prefix_hits"] += use_gpu
        self.stats["cpu_offload_hits"] += use_cpu

        # 1. Pin GPU-resident RadixTree prefix nodes FIRST (so they cannot be evicted below!)
        for node in gpu_nodes[:use_gpu]:
            bid = self._pin_gpu_node(node)
            seq.block_table.append(bid)

        # Pin the entire CPU suffix before selecting ANY victim. A GPU eviction
        # may need an L2 slot, including one of the *later* pages in this hit.
        sources = cpu_nodes[:use_cpu]
        for node in sources:
            node.ref_count += 1
        try:
            for node in sources:
                bid = self._allocate_fresh_gpu_block()
                seq.block_table.append(bid)
                self.offload.prefetch_block_async(node.cpu_block_id, bid)
                node.gpu_block_id = bid
                node.last_access = self._tick()
                node.parent.gpu_children += 1
                self.gpu_block_to_node[bid] = node
                self.hash_to_block_id[node.block_hash] = bid
                if self.events is not None:
                    self.events.append((True, node.block_hash))
            for _ in range(use_gpu + use_cpu, seq.num_blocks):
                seq.block_table.append(self._allocate_fresh_gpu_block())
        except Exception:
            for node in sources:
                if node.gpu_block_id == -1:
                    node.ref_count -= 1
                    self._push_cpu_evictable(node)
            self.deallocate(seq)
            raise
        seq.num_cached_tokens = (use_gpu + use_cpu) * self.block_size

    def deallocate(self, seq: Sequence):
        for bid in reversed(seq.block_table):
            assert self.gpu_ref_counts[bid] > 0
            self.gpu_ref_counts[bid] -= 1
            node = self.gpu_block_to_node[bid]
            if node is not None:
                node.ref_count -= 1
                node.last_access = self._tick()
                if self.gpu_ref_counts[bid] == 0:
                    self.used_block_ids.discard(bid)
                    self.cached_free_gpu_blocks.add(bid)
                    self._push_gpu_evictable(node)
            else:
                if self.gpu_ref_counts[bid] == 0:
                    self.used_block_ids.discard(bid)
                    self.unused_gpu_blocks.append(bid)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return self.num_free_gpu_blocks >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_fresh_gpu_block())

    def hash_blocks(self, seq: Sequence):
        """Insert newly completed full KV blocks into the RadixTree."""
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start >= end:
            return

        # Locate parent node for block `start - 1`
        if start > 0:
            parent = self.gpu_block_to_node[seq.block_table[start - 1]]
            if parent is None:
                # Reconstruct prefix chain if an earlier block was somehow unhashed
                parent = self._ensure_chain(seq, start)
        else:
            parent = self.root

        h = parent.block_hash
        for i in range(start, end):
            bid = seq.block_table[i]
            toks = tuple(seq.block(i))
            h = self.compute_hash(toks, h)

            existing = parent.children.get(h)
            if existing is not None and existing.token_ids == toks:
                if existing.gpu_block_id == bid:
                    existing.last_access = self._tick()
                    self._push_gpu_evictable(existing)
                    parent = existing
                    continue
                if existing.gpu_block_id != -1:
                    # A concurrent prefill already published this immutable
                    # page. Keep its ancestors pinned while this row is live.
                    assert self.gpu_block_to_node[bid] is None and self.gpu_ref_counts[bid] == 1
                    seq.block_table[i] = self._pin_gpu_node(existing)
                    self.gpu_ref_counts[bid] = 0
                    self.used_block_ids.remove(bid)
                    self.unused_gpu_blocks.append(bid)
                    parent = existing
                    continue
                # Existing node was CPU-only (or metadata-only): attach our GPU block to it!
                existing.gpu_block_id = bid
                existing.ref_count = self.gpu_ref_counts[bid]
                existing.last_access = self._tick()
                parent.gpu_children += 1
                self.gpu_block_to_node[bid] = existing
                if self.events is not None and h not in self.hash_to_block_id:
                    self.events.append((True, h))
                self.hash_to_block_id[h] = bid
                parent = existing
            else:
                node = RadixNode(
                    block_hash=h,
                    token_ids=toks,
                    parent=parent,
                    gpu_block_id=bid,
                    ref_count=self.gpu_ref_counts[bid],
                    last_access=self._tick(),
                )
                parent.children[h] = node
                parent.gpu_children += 1
                self.gpu_block_to_node[bid] = node
                if self.events is not None and h not in self.hash_to_block_id:
                    self.events.append((True, h))
                self.hash_to_block_id[h] = bid
                parent = node

    def _ensure_chain(self, seq: Sequence, up_to: int) -> RadixNode:
        cur = self.root
        h = -1
        for i in range(up_to):
            toks = tuple(seq.block(i))
            h = self.compute_hash(toks, h)
            child = cur.children.get(h)
            if child is None:
                bid = seq.block_table[i]
                child = RadixNode(
                    block_hash=h,
                    token_ids=toks,
                    parent=cur,
                    gpu_block_id=bid,
                    ref_count=self.gpu_ref_counts[bid],
                    last_access=self._tick(),
                )
                cur.children[h] = child
                cur.gpu_children += 1
                self.gpu_block_to_node[bid] = child
                self.hash_to_block_id[h] = bid
            cur = child
        return cur

    def telemetry(self) -> dict:
        total = max(1, self.stats["prompt_blocks_total"])
        out = {
            **self.stats,
            "gpu_blocks_total": self.num_blocks,
            "gpu_blocks_used": len(self.used_block_ids),
            "gpu_blocks_cached_free": len(self.cached_free_gpu_blocks),
            "gpu_blocks_unused": len(self.unused_gpu_blocks),
            "gpu_prefix_hit_rate": round(self.stats["gpu_prefix_hits"] / total, 4),
            "total_prefix_hit_rate": round(
                (self.stats["gpu_prefix_hits"] + self.stats["cpu_offload_hits"]) / total, 4
            ),
        }
        if self.offload is not None:
            out["cpu_blocks_total"] = self.offload.num_cpu_blocks
            out["d2h_blocks"] = self.offload.d2h_blocks
            out["h2d_blocks"] = self.offload.h2d_blocks
        return out


class _FreeCountView:
    def __init__(self, mgr: RadixBlockManager):
        self._mgr = mgr

    def __len__(self) -> int:
        return self._mgr.num_free_gpu_blocks
