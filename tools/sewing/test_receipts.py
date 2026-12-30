import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import receipts


class CheckpointTests(unittest.TestCase):
    def test_fixed_material_and_archived_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "contact").mkdir()
            seed = folder / "baseline"
            seed.mkdir()
            name = "grade"
            path = seed / (name + ".trial.json")
            path.write_bytes(b"first")
            record = receipts.inputs({"material": "fixed"}, name, {"full": True}, revise=seed)
            outputs = receipts.paths(record)
            self.assertEqual(len(outputs), 6)
            for file in outputs:
                (folder / file).write_bytes(file.encode())
            receipts.save(folder, record)
            with patch.dict("os.environ", {"ZF_RESUME": "0"}):
                self.assertFalse(receipts.reusable(folder, record))
            with patch.dict("os.environ", {"ZF_RESUME": "1"}):
                self.assertTrue(receipts.reusable(folder, record))
                self.assertFalse(receipts.reusable(folder, {**record, "material": "new"}))
                path.write_bytes(b"different")
                alt = receipts.inputs({"material": "fixed"}, name, {"full": True}, revise=seed)
                self.assertFalse(receipts.reusable(folder, alt))
                child = folder / outputs[-1]
                child.write_bytes(b"truncated")
                self.assertFalse(receipts.reusable(folder, record))
                child.unlink()
                self.assertFalse(receipts.reusable(folder, record))
