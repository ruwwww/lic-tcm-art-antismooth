"""Array-based rANS for CompressAI's 16-bit CDFs and 4-bit bypass values."""

import numpy as np
import torch
from numba import njit


# One 64-bit state, renormalized with little-endian 32-bit words.
LOWER = 1 << 31
PRECISION = 16
MASK = (1 << PRECISION) - 1


@njit(cache=True, nogil=True, boundscheck=True)
def _encode(symbols, indexes, cdf, lengths, offsets):
    # Even an escaped int32 needs at most two words, plus the final state.
    words = np.empty(2 * symbols.size + 2, dtype=np.uint32)
    pos = words.size
    state = LOWER
    for i in range(symbols.size - 1, -1, -1):
        row = indexes[i]
        end = lengths[row] - 2
        value = symbols[i] - offsets[row]
        if value < 0 or value >= end:
            raw = -2 * value - 1 if value < 0 else 2 * (value - end)
            value = end
            digits = 0
            while raw >> (4 * digits):
                digits += 1
            # The decoder reads the length first, then low nibbles first.
            for j in range(digits - 1, -2, -1):
                nibble = digits if j < 0 else (raw >> (4 * j)) & 15
                if state >= (1 << 59):
                    pos -= 1
                    words[pos] = state
                    state >>= 32
                state = (state << 4) | nibble
        start = cdf[row, value]
        freq = cdf[row, value + 1] - start
        if state >= (freq << 47):
            pos -= 1
            words[pos] = state
            state >>= 32
        state = ((state // freq) << PRECISION) + state % freq + start
    words[pos - 2] = state
    words[pos - 1] = state >> 32
    return words[pos - 2:]


@njit(cache=True, nogil=True, boundscheck=True)
def _decode(words, pos, state, indexes, cdf, lengths, offsets):
    symbols = np.empty(indexes.size, dtype=np.int32)
    for i in range(indexes.size):
        row = indexes[i]
        end = lengths[row] - 2
        slot = state & MASK
        lo, hi = 0, end + 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if cdf[row, mid] <= slot:
                lo = mid
            else:
                hi = mid
        start = cdf[row, lo]
        freq = cdf[row, lo + 1] - start
        state = freq * (state >> PRECISION) + slot - start
        if state < LOWER:
            state = (state << 32) | words[pos]
            pos += 1
        value = lo
        if lo == end:
            digits = state & 15
            state >>= 4
            if state < LOWER:
                state = (state << 32) | words[pos]
                pos += 1
            if digits > 9:
                raise ValueError("Invalid rANS bypass length")
            raw = 0
            for j in range(digits):
                raw |= (state & 15) << (4 * j)
                state >>= 4
                if state < LOWER:
                    state = (state << 32) | words[pos]
                    pos += 1
            value = -(raw >> 1) - 1 if raw & 1 else (raw >> 1) + end
        symbols[i] = value + offsets[row]
    return symbols, pos, state


def tables(gaussian):
    return tuple(t.cpu().numpy() for t in (
        gaussian.quantized_cdf, gaussian.cdf_length, gaussian.offset
    ))


def encode(symbols, indexes, cdfs):
    return _encode(symbols.cpu().numpy(), indexes.cpu().numpy(), *cdfs).tobytes()


class Decoder:
    def __init__(self, stream, cdfs):
        self.words = np.frombuffer(stream, dtype="<u4")
        self.state = int.from_bytes(stream[:8], "little")
        if not LOWER <= self.state < (1 << 63):
            raise ValueError("Invalid initial rANS state")
        self.pos = 2
        self.cdfs = cdfs

    def decode(self, indexes):
        values, self.pos, self.state = _decode(
            self.words, self.pos, self.state, indexes.flatten().cpu().numpy(), *self.cdfs
        )
        return torch.from_numpy(values).reshape(indexes.shape)

