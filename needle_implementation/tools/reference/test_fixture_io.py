"""Negative checks for the fixture integrity gate; requires NumPy, not PyTorch."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fixture_io import array_record, verify_arrays, verify_directory, write_arrays


class FixtureIntegrityTests(unittest.TestCase):
    def test_rejects_changed_value_shape_dtype_and_name(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'arrays.npz'
            original = np.arange(6, dtype=np.float32).reshape(2, 3)
            records = write_arrays(path, {'x': original})
            verify_arrays(path, records)
            variants = [{'x': original + 1}, {'x': original.reshape(3, 2)},
                        {'x': original.astype(np.float64)}, {'y': original}]
            for variant in variants:
                with self.subTest(variant=list(variant)):
                    np.savez_compressed(path, **variant)
                    with self.assertRaises(ValueError):
                        verify_arrays(path, records)

    def test_scalar_shape_is_distinct_from_length_one_vector(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'arrays.npz'
            records = write_arrays(path, {'sigma': np.asarray(5, dtype=np.float32)})
            self.assertEqual(records['sigma']['shape'], [])
            verify_arrays(path, records)
            np.savez_compressed(path, sigma=np.asarray([5], dtype=np.float32))
            with self.assertRaises(ValueError):
                verify_arrays(path, records)

    def test_rejects_object_and_nonfinite_arrays(self):
        for value in (np.array([object()]), np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                array_record(value)

    def test_checks_auxiliary_metadata_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            aux = directory / 'mapping.json'
            aux.write_text('{}')
            records = write_arrays(directory / 'arrays.npz', {'x': np.zeros(3)})
            manifest = {'archives': {'arrays.npz': records},
                        'files_sha256': {'mapping.json': hashlib.sha256(aux.read_bytes()).hexdigest()}}
            (directory / 'manifest.json').write_text(json.dumps(manifest))
            verify_directory(directory)
            aux.write_text('{"wrong": true}')
            with self.assertRaises(ValueError):
                verify_directory(directory)


if __name__ == '__main__':
    unittest.main()
