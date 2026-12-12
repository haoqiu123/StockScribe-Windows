import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app.utils import atomic_write_text


class AtomicRecordTests(unittest.TestCase):
    def test_disk_flush_failure_keeps_previous_record(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'task.json';target.write_text('old')
            with patch('app.utils.os.fsync',side_effect=OSError('disk flush failed')), \
                 patch('app.utils.os.replace') as replace:
                with self.assertRaises(OSError):atomic_write_text(target,'new')
            replace.assert_not_called()
            self.assertEqual(target.read_text(),'old')
            self.assertEqual(list(Path(directory).glob('*.tmp')),[])

    def test_transient_lock_retries_and_preserves_old_record_until_commit(self):
        import os
        original=os.replace
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'task.json';target.write_text('old')
            calls=[]
            def replace(source,destination):
                calls.append(source)
                self.assertEqual(target.read_text(),'old')
                if len(calls)<3:raise PermissionError(13,'locked')
                original(source,destination)
            with patch('app.utils.os.replace',side_effect=replace),patch('app.utils.time.sleep'):
                atomic_write_text(target,'new')
            self.assertEqual(target.read_text(),'new')
            self.assertEqual(len(calls),3)
            self.assertEqual(list(Path(directory).glob('*.tmp')),[])

    def test_permanent_lock_keeps_old_record_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'task.json';target.write_text('old')
            with patch('app.utils.os.replace',side_effect=PermissionError(13,'denied')) as replace,patch('app.utils.time.sleep'):
                with self.assertRaises(PermissionError):atomic_write_text(target,'new')
            self.assertEqual(replace.call_count,6)
            self.assertEqual(target.read_text(),'old')
            self.assertEqual(list(Path(directory).glob('*.tmp')),[])
