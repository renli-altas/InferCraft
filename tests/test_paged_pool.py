"""Paged tensor storage can be checked on CPU, without model weights."""

import unittest

import torch

from infercraft.kv_cache.paged_pool import PagedKVCachePool


class TestPagedKVCachePool(unittest.TestCase):
    def make_pool(self, dtype=torch.bfloat16, device="cpu"):
        return PagedKVCachePool(2, 3, 16, 2, 64, dtype, torch.device(device))

    def test_shape_dtype_device_and_layer_views(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                pool = self.make_pool(dtype)
                self.assertEqual(pool.num_layers, 2)
                self.assertEqual(pool.block_size, 16)
                for tensor in (pool.k, pool.v):
                    self.assertEqual(tuple(tensor.shape), (2, 3, 16, 2, 64))
                    self.assertEqual(tensor.dtype, dtype)
                    self.assertEqual(tensor.device, torch.device("cpu"))
                    self.assertTrue(tensor.is_contiguous())
                self.assertEqual(pool.k_cache(1).data_ptr(), pool.k[1].data_ptr())
                self.assertEqual(pool.v_cache(1).data_ptr(), pool.v[1].data_ptr())

    def test_layers_and_kv_storage_are_independent(self):
        pool = self.make_pool()
        pool.k.zero_()
        pool.v.zero_()
        pool.k_cache(0)[2, 15, 1, 7] = 42
        self.assertEqual(pool.k[0, 2, 15, 1, 7].item(), 42)
        self.assertEqual(torch.count_nonzero(pool.k_cache(1)).item(), 0)
        self.assertEqual(torch.count_nonzero(pool.v).item(), 0)

    def test_byte_accounting_includes_both_k_and_v_and_all_layers(self):
        for dtype, itemsize in ((torch.bfloat16, 2), (torch.float32, 4)):
            with self.subTest(dtype=dtype):
                pool = self.make_pool(dtype)
                # 2(K/V) * 2(layers) * 2(heads) * 64(dim) * itemsize.
                expected_per_token = 512 * itemsize
                self.assertEqual(pool.bytes_per_token(2, 2, 64, itemsize), expected_per_token)
                self.assertEqual(pool.total_bytes(), 3 * 16 * expected_per_token)

    def test_nonpositive_dimensions_are_rejected(self):
        for axis in range(5):
            for invalid in (0, -1):
                dims = [2, 3, 16, 2, 64]
                dims[axis] = invalid
                with self.subTest(axis=axis, invalid=invalid), self.assertRaises(ValueError):
                    PagedKVCachePool(*dims, torch.bfloat16, torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
    def test_cuda_allocation(self):
        pool = self.make_pool(device="cuda:0")
        self.assertEqual(pool.k.device, torch.device("cuda:0"))
        self.assertEqual(pool.v.device, torch.device("cuda:0"))
