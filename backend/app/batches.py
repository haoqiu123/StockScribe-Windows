"""Durable, deliberately sequential playlist queue over the existing task manager."""
from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from .models import TaskOptions
from .task_manager import TaskCapacityError, TaskNotFoundError
from .utils import sanitize_filename, atomic_write_text

logger = logging.getLogger(__name__)


class BatchImport(BaseModel):
    url: str = Field(max_length=2048)
    reverse: bool = True


class BatchAction(BaseModel):
    action: Literal['start', 'pause', 'retry', 'select']
    video_ids: list[str] = Field(default_factory=list, max_length=1000)


class BatchManager:
    def __init__(self, manager):
        self.manager = manager
        self.directory = manager.settings.data_dir / 'batches'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.archive_lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.batches = {}
        for path in self.directory.glob('*.json'):
            try:
                batch = json.loads(path.read_text(encoding='utf-8'))
                if path.stem != batch['id'] or len(batch['id']) != 32:
                    continue
                # Restart requires explicit resume, but retains completed items.
                batch['running'] = False
                self.batches[batch['id']] = batch
            except (ValueError, KeyError):
                logger.warning('Ignoring unreadable batch %s', path.name)

    def start_worker(self):
        self.thread = threading.Thread(target=self._work, daemon=True, name='playlist-queue')
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=10)

    def _save(self, batch):
        target = self.directory / f"{batch['id']}.json"
        atomic_write_text(target, json.dumps(batch, ensure_ascii=False, indent=2))

    def import_playlist(self, url, reverse=True):
        playlist = self.manager.media.playlist(url)
        entries = list(reversed(playlist['entries'])) if reverse else playlist['entries']
        with self.lock:
            batch = {'id': uuid.uuid4().hex, 'title': playlist['title'], 'url': playlist['url'],
                     'running': False, 'error': None,
                     'entries': [dict(item, selected=True, status='waiting', task_id=None,
                                      error=None, progress=0) for item in entries]}
            self._save(batch)
            self.batches[batch['id']] = batch
            return copy.deepcopy(batch)

    def get(self, batch_id):
        with self.lock:
            if batch_id not in self.batches:
                raise KeyError(batch_id)
            return copy.deepcopy(self.batches[batch_id])

    def list(self):
        with self.lock:
            return [dict(id=b['id'], title=b['title'], running=b['running'],
                         total=len(b['entries']), completed=sum(e['status']=='completed' for e in b['entries']))
                    for b in reversed(list(self.batches.values()))]

    def action(self, batch_id, action, video_ids=()):
        with self.lock:
            batch = self.batches[batch_id]
            if action == 'pause':
                batch['running'] = False
            elif action == 'start':
                batch['running'] = True
                batch['error'] = None
            elif action == 'retry':
                if batch['running']:
                    raise ValueError('请先暂停批次再重试失败项目')
                for entry in batch['entries']:
                    if entry['status'] == 'failed':
                        entry.update(status='waiting', task_id=None, error=None, progress=0)
                batch['error'] = None
            elif action == 'select':
                if batch['running']:
                    raise ValueError('请先暂停批次再更改选择')
                selected = set(video_ids)
                for entry in batch['entries']:
                    if entry['status'] == 'waiting':
                        entry['selected'] = entry['video_id'] in selected
            self._save(batch)
            return copy.deepcopy(batch)

    def tick(self):
        with self.lock:
            in_flight = False
            for batch in self.batches.values():
                before = json.dumps(batch, ensure_ascii=False)
                for entry in batch['entries']:
                    if not entry['task_id'] or entry['status'] in {'completed', 'failed'}:
                        continue
                    try:
                        task = self.manager.get(entry['task_id'])
                        entry.update(status=str(task.status), progress=task.progress, error=task.error)
                        if str(task.status) not in {'completed', 'failed'}:
                            in_flight = True
                        elif str(task.status) == 'failed':
                            # Stop on errors instead of hammering YouTube with 300 failed requests.
                            batch['running'] = False
                            batch['error'] = '有视频失败，批次已暂停。处理问题后可重试失败项，或继续剩余视频。'
                    except TaskNotFoundError:
                        entry.update(status='failed', error='任务记录缺失，请重试', progress=0)
                        batch['running'] = False
                if json.dumps(batch, ensure_ascii=False) != before:
                    self._save(batch)
            if in_flight:
                return
            for batch in self.batches.values():
                if not batch['running']:
                    continue
                entry = next((e for e in batch['entries'] if e['selected'] and e['status']=='waiting'), None)
                if entry is None:
                    batch['running'] = False
                    self._save(batch)
                    continue
                try:
                    task = self.manager.create_url_task(entry['url'], TaskOptions())
                except TaskCapacityError:
                    return  # Respect the existing global queue limit.
                entry.update(task_id=task.id, status=str(task.status), progress=task.progress,
                             error=task.error)
                self._save(batch)
                return  # One batch video at a time, across all batches.

    def _work(self):
        while not self.stop.wait(3):
            try:
                self.tick()
            except Exception:
                logger.exception('Batch scheduling failed')
                with self.lock:
                    for batch in self.batches.values():
                        if batch['running']:
                            batch['running'] = False
                            batch['error'] = '批量调度异常，已暂停。请检查服务后继续。'

    def archive(self, batch_id):
        if not self.archive_lock.acquire(blocking=False):
            raise ValueError('字幕合集正在打包，请稍候再试')
        try:
            return self._archive(batch_id)
        finally:
            self.archive_lock.release()

    def _archive(self, batch_id):
        batch = self.get(batch_id)
        completed = [e for e in batch['entries'] if e['status']=='completed']
        if not completed:
            raise ValueError('还没有已完成的视频可导出')
        handle, name = tempfile.mkstemp(prefix='stockscribe-batch-', suffix='.zip')
        os.close(handle)
        path = Path(name)
        try:
            with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as output:
                for index, entry in enumerate(batch['entries'], 1):
                    if entry['status'] != 'completed':
                        continue
                    prefix = f"{index:03d}_{sanitize_filename(entry['title'], max_length=65)}_{entry['video_id']}"
                    for kind in ('srt', 'txt'):
                        output.write(self.manager.export_path(entry['task_id'], kind), f'{prefix}.{kind}')
                output.writestr('清单.json', json.dumps(batch, ensure_ascii=False, indent=2))
            return path
        except Exception:
            path.unlink(missing_ok=True)
            raise


def register_batches(app, batches):
    def guard(request):
        origin = request.headers.get('origin')
        if request.headers.get('sec-fetch-site') == 'cross-site' or (
                origin and origin.rstrip('/') != str(request.base_url).rstrip('/')):
            raise HTTPException(403, '请从本站打开批量处理页面')

    @app.get('/api/batches')
    def listing():
        return {'batches': batches.list()}

    @app.post('/api/batches')
    def importing(body: BatchImport, request: Request):
        guard(request)
        try:
            return batches.import_playlist(body.url, body.reverse)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get('/api/batches/{batch_id}')
    def get(batch_id: str):
        try:
            return batches.get(batch_id)
        except KeyError:
            raise HTTPException(404, '批次不存在') from None

    @app.post('/api/batches/{batch_id}')
    def action(batch_id: str, body: BatchAction, request: Request):
        guard(request)
        try:
            return batches.action(batch_id, body.action, body.video_ids)
        except KeyError:
            raise HTTPException(404, '批次不存在') from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get('/api/batches/{batch_id}/download')
    def download(batch_id: str):
        try:
            path = batches.archive(batch_id)
            return FileResponse(path, media_type='application/zip', filename='StockScribe字幕合集.zip',
                                headers={'Cache-Control': 'no-store'},
                                background=BackgroundTask(path.unlink, missing_ok=True))
        except KeyError:
            raise HTTPException(404, '批次不存在') from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except OSError:
            logger.exception('Batch archive could not be read or written: %s', batch_id)
            raise HTTPException(503, '无法读取字幕文件或写入压缩包，请稍后重试。') from None
