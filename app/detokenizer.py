"""Streaming UTF-8 for Qwen byte-level BPE, with a tokenizer-independent fallback."""
import codecs


def _byte_decoder():
    raw = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table = {chr(i): i for i in raw}
    for i in range(256):
        if chr(i) not in table:
            table[chr(256 + len(table) - len(raw))] = i
    return table


_BYTES = _byte_decoder()


class IncrementalDetokenizer:
    def __init__(self, tokenizer, skip_special_tokens=True):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.tokens = []
        self.emitted = ""
        self.total_tokens = 0
        backend = getattr(tokenizer, "backend_tokenizer", None)
        self.byte_level = type(getattr(backend, "decoder", None)).__name__ == "ByteLevel"
        if self.byte_level:
            self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            self.special = set(tokenizer.all_special_ids)
            self.added = tokenizer.get_added_vocab()

    def _decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=self.skip_special_tokens,
                                     clean_up_tokenization_spaces=False)

    def push(self, token_id: int, finished: bool = False) -> str:
        self.total_tokens += 1
        if self.byte_level:
            raw = b""
            if not (self.skip_special_tokens and token_id in self.special):
                token = self.tokenizer.convert_ids_to_tokens(token_id)
                if token:
                    raw = token.encode() if token in self.added else bytes(_BYTES[c] for c in token)
            return self.decoder.decode(raw, final=finished)

        # Generic tokenizers may have context-sensitive spacing. Slide only at
        # a clean boundary. Interior replacement characters are already stable.
        self.tokens.append(token_id)
        full = self._decode(self.tokens)
        stable = full if finished else full.rstrip("\ufffd")
        delta = stable[len(self.emitted):]
        self.emitted = stable
        if len(self.tokens) >= 8 and stable == full:
            for keep in (4, 3, 2, 1):
                tail = self._decode(self.tokens[-keep:])
                if not tail.startswith("\ufffd") and full.endswith(tail):
                    self.tokens = self.tokens[-keep:]
                    self.emitted = tail
                    break
        return delta
