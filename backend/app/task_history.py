"""A rebuildable index of task headers. The per-task JSON remains authoritative."""
from __future__ import annotations

import json
import logging

from .config import Settings
from .models import TaskHeader
from .utils import atomic_write_text

logger = logging.getLogger(__name__)


def read_task_headers(settings: Settings) -> dict[str, TaskHeader]:
    index = settings.cache_dir / "task-history-v1.json"
    try:
        cached = json.loads(index.read_bytes())
        if not isinstance(cached, dict):
            cached = {}
    except (OSError, ValueError):
        cached = {}

    current = {}
    headers = {}
    for metadata in settings.tasks_dir.glob("*/task.json"):
        task_id = metadata.parent.name
        try:
            stat = metadata.stat()
            stamp = [stat.st_size, stat.st_mtime_ns]
            entry = cached.get(task_id)
            header = None
            if isinstance(entry, dict) and entry.get("stamp") == stamp:
                try:
                    header = TaskHeader.model_validate(entry.get("header"))
                except ValueError:
                    pass
            if header is None or header.id != task_id:
                header = TaskHeader.model_validate_json(metadata.read_bytes())
                if header.id != task_id:
                    raise ValueError("task ID does not match its directory")
                entry = {"stamp": stamp, "header": header.model_dump(mode="json")}
            headers[task_id] = header
            current[task_id] = entry
        except (OSError, ValueError):
            logger.warning("Ignoring unreadable task metadata: %s", metadata)

    if current != cached:
        try:
            index.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(index, json.dumps(current, ensure_ascii=False, separators=(",", ":")))
        except OSError:
            logger.warning("Could not save task history index; it can be rebuilt on next start")
    return headers
