"""Compatibility checks for the optimized entropy coder and window attention."""

import unittest

import torch
from compressai.ans import BufferedRansEncoder
from compressai.entropy_models import GaussianConditional

from models.tcm import WMSA, array_ans, fused_attention, get_scale_table


class CodecTests(unittest.TestCase):
    @unittest.skipIf(array_ans is None, "Numba unavailable")
    def test_compressai_compatibility(self):
        gaussian = GaussianConditional(None)
        gaussian.update_scale_table(get_scale_table())
        cdfs = array_ans.tables(gaussian)
        generator = torch.Generator().manual_seed(123)
        indexes = torch.randint(64, (16384,), dtype=torch.int32, generator=generator)
        symbols = torch.randint(-5, 6, indexes.shape, dtype=torch.int32, generator=generator)
        # Exercise both signs of overflow, including multi-nibble bypass values.
        symbols[::8] = 40000
        symbols[1::8] = -1000000
        reference = BufferedRansEncoder()
        reference.encode_with_indexes(symbols.tolist(), indexes.tolist(), *(a.tolist() for a in cdfs))
        stream = reference.flush()
        self.assertEqual(array_ans.encode(symbols, indexes, cdfs), stream)
        decoder = array_ans.Decoder(stream, cdfs)
        decoded = torch.cat([decoder.decode(part) for part in indexes.chunk(5)])
        self.assertTrue(torch.equal(decoded, symbols))
        self.assertEqual(decoder.state, array_ans.LOWER)
        self.assertEqual(decoder.pos, len(decoder.words))

    @unittest.skipUnless(torch.cuda.is_available() and fused_attention, "Requires Triton and CUDA")
    @torch.inference_mode()
    def test_window_attention(self):
        generator = torch.Generator(device="cuda").manual_seed(123)
        for dim in (8, 16, 32):
            for shift in (False, True):
                with self.subTest(dim=dim, shift=shift):
                    module = WMSA(128, 128, dim, 8, "SW" if shift else "W").cuda()
                    qkv = torch.randn(2, 15, 64, 384, device="cuda", dtype=torch.float16,
                                      generator=generator)
                    reference = module._attention(qkv.float(), 3, 5)
                    actual = fused_attention(qkv, module.relative_embedding(), 3, 5, shift)
                    torch.testing.assert_close(actual.float(), reference, atol=0.002, rtol=0.002)

