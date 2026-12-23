"""The prompts chapter 8 sends, as token ids, built the same way on every machine.

The 6-turn session of section 8.4: A1, A2, B1, A3, B2, A4. Both agents open on the same
2,048 tokens of instructions and tool list; agent A's repository is vLLM 0.30.0's own
vllm/v1/ source and agent B's is vllm/model_executor/, cut with the model's tokenizer.
A turn is the previous prompt, a scripted 180-token answer and a 50-token question, so
every engine is sent the same ids and a hash of them proves it (control 2). The engine
writes its own answer, which no later turn reuses.

radix.py builds the same session from counters for the laptop; this file builds it from
real text for the card. test_run.py checks the 2 have the same turn lengths.
"""
import hashlib

import prompts  # chapter 6's corpus helpers, on the path engines.py sets

OPENING, SESSION, QUESTION, ANSWER = 2_048, 128_000, 50, 180
INSTRUCTIONS = ("You are a coding agent working in one repository. Read the files below, "
                "answer the question at the end, and call a tool when you need to read, "
                "search or edit a file. Tools: read_file(path), search(pattern), "
                "replace_in_file(path, old, new), list_dir(path), run_tests(target), "
                "finish(summary).\n")


class Source:
    """Disjoint runs of corpus tokens, handed out in order, so no 2 pieces match."""

    def __init__(self, tok, root, subdir, need):
        if tok.exact:
            self.ids = prompts.take(prompts.corpus_ids(tok, root, subdir, need), need, subdir)
        else:
            base = {"v1": 1_000_000, "model_executor": 3_000_000, "entrypoints": 5_000_000,
                    "attention": 7_000_000}[subdir]
            self.ids = list(range(base, base + need))  # dry run: distinct stand-ins
        self.at = 0

    def take(self, n):
        out = self.ids[self.at:self.at + n]
        if len(out) < n:
            raise SystemExit(f"the corpus ran out: {n} tokens needed")
        self.at += n
        return out


def opening(tok, filler):
    head = tok.encode(INSTRUCTIONS) if tok.exact else [11] * 60
    return (head + filler.take(OPENING - len(head)))[:OPENING]


def build(tok, root):
    """The 6 turns in order, each {turn, agent, ids, sha}, and the scripted pieces."""
    shared = Source(tok, root, "entrypoints", OPENING + 8 * (QUESTION + ANSWER))
    first = opening(tok, shared)
    turns = {}
    for agent, subdir in (("A", "v1"), ("B", "model_executor")):
        repo = Source(tok, root, subdir, SESSION - OPENING)
        prompt = first + repo.take(SESSION - OPENING) + shared.take(QUESTION)
        seq = [prompt]
        for _ in range(3):
            seq.append(seq[-1] + shared.take(ANSWER) + shared.take(QUESTION))
        turns[agent] = seq
    order = [("A1", "A", 0), ("A2", "A", 1), ("B1", "B", 0), ("A3", "A", 2), ("B2", "B", 1),
             ("A4", "A", 3)]
    return [{"turn": t, "agent": a, "ids": turns[a][k], "tokens": len(turns[a][k]),
             "sha": sha(turns[a][k])} for t, a, k in order]


def decode(tok, ids):
    return tok.tok.decode(ids)


def canonical(tok, ids):
    """`ids` changed as little as possible so that their text tokenizes back to them.

    session.build joins runs of ids, and at a join the text can tokenize another way, so
    the same prompt sent as text and as ids would share no cache past the first join. One
    trip through the text settles it.
    """
    for _ in range(6):
        again = tok.encode(decode(tok, ids))
        if again == ids:
            return ids
        ids = again
    raise RuntimeError("the prompt's text does not settle on one list of token ids")


class WarmTurns:
    """m02's warm turns: one long prompt, then new tokens no earlier turn has sent.

    Every turn exists as text and as the ids that text tokenizes to, so a server fed text
    and a server fed ids find the same cached prefix. All are built before any engine
    starts, because tokenizing 560,000 characters takes the processor about 0.4 seconds.
    """

    def __init__(self, tok, root, base_ids):
        self.tok = tok
        self.base = canonical(tok, base_ids)
        self.base_text = decode(tok, self.base)
        self.pieces = Source(tok, root, "entrypoints", 120_000)
        self.pieces.at = 20_000                 # past everything build() took

    def next(self, n):
        """{text, ids, new}: `new` counts the tokens after the part shared with the base."""
        take = n
        piece = self.pieces.take(n + 40)
        for _ in range(12):
            text = self.base_text + "\n" + decode(self.tok, piece[:take])
            ids = self.tok.encode(text)
            new = len(ids) - shared(ids, self.base)
            if new == n or not 0 < take + n - new <= len(piece):
                break
            take += n - new
        if abs(new - n) > 3:
            raise RuntimeError(f"asked for {n} new tokens, the text gives {new}")
        return {"text": text, "ids": ids, "new": new}


def shared(a, b):
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    return next(i for i in range(n) if a[i] != b[i])


def sha(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]

