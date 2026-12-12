import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.batches import BatchManager, register_batches
from app.config import Settings
from app.media import MediaProcessor
from app.task_manager import TaskCapacityError
from fastapi import FastAPI
from fastapi.testclient import TestClient


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manager = Mock(settings=SimpleNamespace(data_dir=self.root))
        entries = [dict(video_id='abcdefghij'+str(i), title='视频'+str(i),
                        url='https://www.youtube.com/watch?v=abcdefghij'+str(i)) for i in range(3)]
        self.manager.media.playlist.return_value = dict(title='会员合集',url='https://www.youtube.com/playlist?list=PL1234567890',entries=entries)
        self.queue = BatchManager(self.manager)
        self.batch = self.queue.import_playlist('playlist')
        self.task = SimpleNamespace(id='a'*32, status='pending', progress=0,error=None)
        self.manager.create_url_task.return_value = self.task
        self.manager.get.return_value = self.task

    def test_import_is_paused_and_reverse_order(self):
        self.queue.tick()
        self.manager.create_url_task.assert_not_called()
        self.assertEqual(self.batch['entries'][0]['video_id'],'abcdefghij2')

    def test_sequential_pause_resume_and_durable_restart(self):
        self.queue.action(self.batch['id'],'start')
        self.queue.tick();self.queue.tick()
        self.assertEqual(self.manager.create_url_task.call_count,1)
        self.queue.action(self.batch['id'],'pause')
        self.task.status='completed';self.task.progress=100
        self.queue.tick()
        self.assertEqual(self.manager.create_url_task.call_count,1)
        self.queue.action(self.batch['id'],'start')
        restored=BatchManager(self.manager)
        self.assertFalse(restored.get(self.batch['id'])['running'])
        self.assertEqual(restored.get(self.batch['id'])['entries'][0]['status'],'completed')
        restored.action(self.batch['id'],'start');restored.tick()
        self.assertEqual(self.manager.create_url_task.call_count,2)
        self.assertEqual(self.manager.create_url_task.call_args.args[0],self.batch['entries'][1]['url'])

    def test_error_pauses_and_explicit_retry_clears_reference(self):
        self.queue.action(self.batch['id'],'start');self.queue.tick()
        self.task.status='failed';self.task.error='Session expired'
        self.queue.tick();self.queue.tick()
        self.assertEqual(self.manager.create_url_task.call_count,1)
        self.assertFalse(self.queue.get(self.batch['id'])['running'])
        self.queue.action(self.batch['id'],'retry')
        entry=self.queue.get(self.batch['id'])['entries'][0]
        self.assertEqual(entry['status'],'waiting');self.assertIsNone(entry['task_id'])

    def test_capacity_and_selection_and_zip(self):
        self.queue.action(self.batch['id'],'select',['abcdefghij1'])
        self.queue.action(self.batch['id'],'start')
        self.manager.create_url_task.side_effect=TaskCapacityError('full')
        self.queue.tick()
        self.assertTrue(self.queue.get(self.batch['id'])['running'])
        self.manager.create_url_task.side_effect=None
        self.queue.tick()
        self.assertEqual(self.manager.create_url_task.call_args.args[0],self.batch['entries'][1]['url'])
        self.task.status='completed';self.task.progress=100;self.queue.tick()
        output=self.root/'test.txt';output.write_text('字幕',encoding='utf-8')
        self.manager.export_path.return_value=output
        path=self.queue.archive(self.batch['id'])
        self.addCleanup(path.unlink,missing_ok=True)
        with zipfile.ZipFile(path) as z:
            self.assertEqual(len(z.namelist()),3)
            self.assertTrue(any(name.endswith('.srt') for name in z.namelist()))

    def test_api_rejects_cross_site_and_unknown_ids(self):
        app=FastAPI();register_batches(app,self.queue)
        client=TestClient(app)
        self.assertEqual(client.post('/api/batches',json={'url':'playlist'},headers={'Origin':'https://evil.invalid'}).status_code,403)
        self.assertEqual(client.get('/api/batches/missing').status_code,404)
        self.assertEqual(client.get('/api/batches').json()['batches'][0]['total'],3)

    def test_duplicate_download_is_rejected_without_blocking_batch_api(self):
        app=FastAPI();register_batches(app,self.queue)
        client=TestClient(app)
        self.queue.archive_lock.acquire()
        try:
            result=client.get(f"/api/batches/{self.batch['id']}/download")
            self.assertEqual(result.status_code,409)
            self.assertIn('正在打包',result.json()['detail'])
            self.assertEqual(client.get('/api/batches').status_code,200)
        finally:
            self.queue.archive_lock.release()

    def test_archive_read_failure_removes_partial_zip_and_reports_error(self):
        entry=self.queue.batches[self.batch['id']]['entries'][0]
        entry.update(status='completed',task_id='a'*32)
        archive=self.root/'partial.zip'
        import os
        handle=os.open(archive,os.O_CREAT|os.O_WRONLY)
        app=FastAPI();register_batches(app,self.queue)
        self.manager.export_path.side_effect=PermissionError('locked')
        with patch('app.batches.tempfile.mkstemp',return_value=(handle,str(archive))), \
             patch('app.batches.logger.exception'):
            result=TestClient(app).get(f"/api/batches/{self.batch['id']}/download")
        self.assertEqual(result.status_code,503)
        self.assertFalse(archive.exists())
        self.assertTrue(self.queue.archive_lock.acquire(blocking=False))
        self.queue.archive_lock.release()

    def test_playlist_canonicalized_deduplicated_and_scoped(self):
        media=MediaProcessor(Settings(_env_file=None,data_dir=self.root))
        info={'title':'合集','entries':[{'id':'abcdefghij1','title':'one'}, {'id':'abcdefghij1'},None,{'id':'../bad'}]}
        with patch.object(media,'_run',return_value=SimpleNamespace(stdout=json.dumps(info))) as run:
            playlist=media.playlist('https://www.youtube.com/watch?v=abcdefghij1&list=PL1234567890&index=307')
            self.assertEqual(len(playlist['entries']),1)
            args=run.call_args.args[0]
            self.assertNotIn('--no-playlist',args)
            self.assertIn('--flat-playlist',args)
            self.assertEqual(args[-1],'https://www.youtube.com/playlist?list=PL1234567890')
            for bad in ['https://evil.invalid/playlist?list=PL1234567890','http://youtube.com:8080/playlist?list=PL1234567890','https://www.youtube.com/watch?v=abcdefghij1']:
                with self.assertRaises(ValueError):media.playlist(bad)


if __name__=='__main__':unittest.main()
