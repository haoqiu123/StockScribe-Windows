"""Run with: .venv-gpu/Scripts/python.exe -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.media import MediaProcessor
from app.runtime import RuntimeSampler
from deploy.windows_gpu import GPUSetupError, configure_node, existing_service, node_available


class WindowsPortTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows exclusive port probe")
    def test_available_port_skips_http_and_busy_port_checks_application_identity(self):
        import io
        with patch("deploy.windows_gpu.socket.socket") as create_socket, \
                patch("deploy.windows_gpu.urllib.request.build_opener") as build_opener:
            self.assertFalse(existing_service())
            build_opener.assert_not_called()
            create_socket.return_value.__enter__.return_value.bind.side_effect = OSError("in use")
            opener = build_opener.return_value
            opener.open.return_value = io.BytesIO(b'{"service":"StockScribe CN","status":"ok"}')
            self.assertTrue(existing_service())
            opener.open.return_value = io.BytesIO(b'{"service":"another app","status":"ok"}')
            with self.assertRaises(GPUSetupError):
                existing_service()

    def test_faster_whisper_can_decode_chinese_wav_path(self):
        from faster_whisper.audio import decode_audio
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / '中文测试.wav'
            with wave.open(str(audio), 'wb') as output:
                output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                output.writeframes(b'\0\0' * 8000)
            decoded = decode_audio(str(audio))
            self.assertEqual(len(decoded), 8000)

    @unittest.skipUnless(os.name == 'nt', 'Windows process memory API')
    def test_windows_runtime_reports_memory(self):
        self.assertGreater(RuntimeSampler().sample()['memory_bytes'], 0)

    def test_media_command_preserves_chinese_json_on_windows(self):
        media = MediaProcessor(Settings(_env_file=None))
        result = media._run([
            sys.executable, "-c",
            "import json; print(json.dumps({'title': '中文视频 · café'}, ensure_ascii=False))",
        ])
        self.assertEqual(json.loads(result.stdout), {"title": "中文视频 · café"})
        self.assertEqual(result.stderr, "")

    def test_tool_diagnostic_with_invalid_utf8_remains_readable(self):
        media = MediaProcessor(Settings(_env_file=None))
        result = media._run([
            sys.executable, "-c", "import sys; sys.stderr.buffer.write(b'warning: \\xff')",
        ])
        self.assertEqual(result.stderr, "warning: \ufffd")

    @unittest.skipUnless(os.name == "nt" and (ROOT / ".runtime/node/node.exe").is_file(),
                         "portable Windows Node is installed by 1-Install-GPU.bat")
    def test_portable_node_works_without_codex_or_system_node(self):
        with patch.dict(os.environ, {"PATH": os.environ.get("SystemRoot", "C:/Windows")}):
            configure_node(ROOT)
            self.assertEqual(Path(shutil.which("node")).resolve(),
                             (ROOT / ".runtime/node/node.exe").resolve())
            self.assertTrue(node_available())


if __name__ == "__main__":
    unittest.main()
