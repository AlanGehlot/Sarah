"""Tokenising text and finding function words in it."""
import re

# "don't" -> "do" + "n't", "it's" -> "it" + "'s", hyphenated words stay whole.
TOKEN_RE = re.compile(
    r"[A-Za-z]+(?=n't\b)|n't\b|'(?:s|re|ve|ll|d|m)\b|[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*|\S"
)


def normalize(text):
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(text.split())


def tokenize(text):
    """Return a list of (token, char_start, char_end)."""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


class SpanFinder:
    """Longest-match finder for (possibly multiword) function-word forms."""

    def __init__(self, form_to_word):
        # form_to_word: {"because of": "because of", "n't": "not", ...}
        self.trie = {}
        self.max_len = 1
        for form, word in form_to_word.items():
            toks = tuple(t for t, _, _ in tokenize(form.lower()))
            if not toks:
                continue
            node = self.trie
            for t in toks:
                node = node.setdefault(t, {})
            node[None] = word
            self.max_len = max(self.max_len, len(toks))

    def find(self, tokens):
        """tokens: list of (tok, start, end). Returns list of (i, j, word)."""
        low = [t.lower() for t, _, _ in tokens]
        out, i, n = [], 0, len(tokens)
        while i < n:
            node, best = self.trie, None
            for j in range(i, min(n, i + self.max_len)):
                node = node.get(low[j])
                if node is None:
                    break
                if None in node:
                    best = (j + 1, node[None])
            if best:
                out.append((i, best[0], best[1]))
                i = best[0]
            else:
                i += 1
        return out
