#!/usr/bin/env python3
"""Two prefix caches side by side, bookkeeping only, no keys or values: it runs on a laptop.

  python radix.py session                 the 6-turn session of section 8.4, both structures
  python radix.py session --pool 206704   the same at another pool size, in tokens
  python radix.py demo                    3 short requests, printed node by node

HashChain is the cache vLLM 0.30.0 keeps: 16-token blocks, each found by a hash of its
tokens and of the block before it, freed tail first onto the end of a free queue and
reused from its front (vllm/v1/core/single_type_kv_cache_manager.py, block_pool.py).
RadixTree is the cache SGLang 0.5.20 keeps: a tree over single tokens, one node for each
prefill chunk a request inserts, eviction by whole leaves in least-recently-used order
(python/sglang/srt/mem_cache/radix_cache.py). Neither stores a key or a value; each
counts which tokens a later request finds.
"""
import argparse
import collections
import heapq
import itertools
import sys

POOL = 206_704          # chapter 6's pool on the L4: FP8 weights, bf16 cache, second start
OPENING = 2_048         # instructions and tool list both agents' prompts start with
SESSION = 128_000       # agent A's session: 120,000 of repository, 8,000 of conversation
QUESTION, ANSWER = 50, 180


# ------------------------------------------------------------------ the radix tree

class Node:
    def __init__(self, key, parent):
        self.key, self.parent, self.children = key, parent, {}
        self.lock, self.last = 0, 0


class RadixTree:
    """A tree over token ids. Each edge holds a run of tokens; a path from the root
    spells a prefix some request has computed."""

    def __init__(self, capacity):
        self.root, self.capacity, self.used, self.clock = Node((), None), capacity, 0, 0

    def match(self, tokens):
        """Return (matched length, the deepest node of the match), splitting a node
        when the match ends inside it, as _match_prefix_helper does."""
        self.clock += 1
        node, n = self.root, 0
        while n < len(tokens) and tokens[n] in node.children:
            child = node.children[tokens[n]]
            k = 0
            while k < len(child.key) and n + k < len(tokens) and child.key[k] == tokens[n + k]:
                k += 1
            if k < len(child.key):
                child = self._split(child, k)
            child.last, node, n = self.clock, child, n + k
        return n, node

    def _split(self, child, k):
        head = Node(child.key[:k], child.parent)
        head.lock, head.last = child.lock, child.last
        head.parent.children[child.key[0]] = head
        child.key, child.parent = child.key[k:], head
        head.children[child.key[0]] = child
        return head

    def insert(self, node, tokens):
        """Hang `tokens` below `node` as one new child; it holds no tokens yet."""
        self.clock += 1
        child = Node(tuple(tokens), node)
        child.last = self.clock
        node.children[child.key[0]] = child
        self.used += len(child.key)
        return child

    def lock(self, node, delta):
        while node is not self.root:
            node.lock += delta
            node = node.parent

    def evict(self, need):
        """Free whole unlocked leaves, least recently used first, until `need` fit."""
        leaves = [(n.last, id(n), n) for n in self._nodes() if not n.children and not n.lock]
        heapq.heapify(leaves)
        freed = 0
        while self.capacity - self.used < need and leaves:
            _, _, leaf = heapq.heappop(leaves)
            parent = leaf.parent
            del parent.children[leaf.key[0]]
            self.used -= len(leaf.key)
            freed += len(leaf.key)
            if parent is not self.root and not parent.children and not parent.lock:
                heapq.heappush(leaves, (parent.last, id(parent), parent))
        return freed

    def _nodes(self):
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            yield n
            stack.extend(n.children.values())

    def depth_of(self, node):
        d = 0
        while node is not self.root:
            d, node = d + len(node.key), node.parent
        return d


def radix_request(tree, prompt, answer, chunk):
    """One request on SGLang's path: match, prefill chunk by chunk, decode, cache.

    Each chunk is inserted as it is computed (cache_unfinished_req), so a long prompt
    becomes a chain of chunk-sized nodes. At the end the last chunk and the answer are
    one node, split at the prompt's end (cache_finished_req). Returns the cached tokens.
    """
    hit, node = tree.match(prompt)
    tree.lock(node, +1)
    pos = hit
    while pos < len(prompt):
        piece = prompt[pos:pos + chunk]
        tree.evict(len(piece))
        new = tree.insert(node, piece)
        tree.lock(node, -1)
        tree.lock(new, +1)
        node, pos = new, pos + len(piece)
    tree.evict(len(answer))             # room for the answer's tokens as it decodes
    tree.insert(node, answer)           # cached with the prompt, until it is evicted
    tree.lock(node, -1)
    return hit


# ------------------------------------------------------------------ the hash chain

class HashChain:
    """vLLM's block pool: fixed blocks, a chained hash per full block, a free queue."""

    def __init__(self, capacity, block=16, placeholder=False):
        self.block = block
        n = capacity // block - (1 if placeholder else 0)
        self.free = collections.OrderedDict((i, None) for i in range(n))
        self.hash_of, self.cached = {}, {}

    def _hashes(self, tokens):
        out, h = [], None
        for i in range(0, len(tokens) - len(tokens) % self.block, self.block):
            h = hash((h, tuple(tokens[i:i + self.block])))
            out.append(h)
        return out

    def request(self, prompt, answer):
        hashes = self._hashes(prompt)
        hits = []
        for h in hashes:
            if h not in self.cached:
                break
            hits.append(self.cached[h])
        if len(hits) * self.block >= len(prompt):     # one token is always computed
            hits.pop()
        for b in hits:
            self.free.pop(b, None)                   # in use: off the free queue
        computed = list(prompt) + list(answer[:-1])  # the last sampled token is never fed back
        need = -(-len(computed) // self.block) - len(hits)
        if need > len(self.free):
            raise RuntimeError("the pool cannot hold one request")
        blocks = list(hits)
        for _ in range(need):
            b, _ = self.free.popitem(last=False)     # least recently freed first
            old = self.hash_of.pop(b, None)
            if old is not None and self.cached.get(old) == b:
                del self.cached[old]                 # evicted
            blocks.append(b)
        for b, h in zip(blocks, self._hashes(computed)):
            if h not in self.cached:
                self.cached[h], self.hash_of[b] = b, h
        for b in reversed(blocks):                   # freed tail first
            if b in self.hash_of:
                self.free[b] = None                  # cached: to the end
            else:
                self.free[b] = None
                self.free.move_to_end(b, last=False)  # no hash: to the front
        return len(hits) * self.block


# ------------------------------------------------------------------ the session

def session_prompts(opening=OPENING, session=SESSION, question=QUESTION, answer=ANSWER):
    """Agent A's turns 1 to 4 and agent B's turns 1 and 2, as scripted token ids.

    Both agents open on the same `opening` tokens. A turn is the last turn's prompt, the
    scripted answer and a new question, so every engine is sent the same ids. The engine
    still writes its own answer, which differs from the script, so its answer is never
    found by the next turn.
    """
    ids = itertools.count(1_000_000)
    shared = [next(ids) for _ in range(opening)]

    def agent():
        prompt = shared + [next(ids) for _ in range(session - opening + question)]
        turns = [prompt]
        for _ in range(3):
            turns.append(turns[-1] + [next(ids) for _ in range(answer + question)])
        return turns

    a, b = agent(), agent()
    order = [("A1", a[0]), ("A2", a[1]), ("B1", b[0]), ("A3", a[2]), ("B2", b[1]), ("A4", a[3])]
    own = itertools.count(9_000_000)
    return [(name, p, [next(own) for _ in range(answer)]) for name, p in order]


def session(pool=POOL, chunk=4_096, block=16, placeholder=False, out=sys.stdout):
    tree, chain = RadixTree(pool), HashChain(pool, block, placeholder)
    rows, sums = [], [0, 0, 0]
    for name, prompt, own in session_prompts():
        c, t = chain.request(prompt, own), radix_request(tree, prompt, own, chunk)
        rows.append((name, len(prompt), c, t))
        sums = [sums[0] + len(prompt), sums[1] + c, sums[2] + t]
    print(f"pool {pool:,} tokens; hash chain {block}-token blocks"
          f"{' less a placeholder block' if placeholder else ''}; radix tree {chunk:,}-token chunks",
          file=out)
    print(f"{'turn':5} {'prompt':>9} {'hash chain':>11} {'radix tree':>11}", file=out)
    for name, n, c, t in rows:
        print(f"{name:5} {n:>9,} {c:>11,} {t:>11,}", file=out)
    print(f"{'hit':5} {'':>9} {100 * sums[1] / sums[0]:>10.1f}% {100 * sums[2] / sums[0]:>10.1f}%",
          file=out)
    return rows


def demo():
    tree = RadixTree(10_000)
    for text in ("the repo then question one", "the repo then question two", "the other repo"):
        hit = radix_request(tree, text.split(), ["<answer>"], chunk=2)
        print(f"{text!r}: {hit} words found")
    for n in tree._nodes():
        print(f"  node {' '.join(n.key)!r} at depth {tree.depth_of(n.parent)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["session", "demo"])
    p.add_argument("--pool", type=int, default=POOL, help="cache pool in tokens")
    p.add_argument("--chunk", type=int, default=4_096, help="the radix tree's prefill chunk")
    p.add_argument("--block", type=int, default=16, help="the hash chain's block size")
    p.add_argument("--placeholder", action="store_true",
                   help="take one block out of the pool, as vLLM's block_pool.py does")
    a = p.parse_args(argv)
    if a.what == "demo":
        demo()
    else:
        session(a.pool, a.chunk, a.block, a.placeholder)


if __name__ == "__main__":
    main()
