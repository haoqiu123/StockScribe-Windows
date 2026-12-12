import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import Settings
from app.media import MediaError, MediaProcessor, SubtitleChoice
from app.ytdlp_update import YtDlpRelease, YtDlpUpdateError, YtDlpUpdater


URL = "https://www.youtube.com/watch?v=TestClip003"
OLD, NEW = "2026.10.21", "2026.11.23"
FORMAT_ERROR = (
    "WARNING: [youtube] test: n challenge solving failed: Some formats may be missing.\n"
    "ERROR: [youtube] test: Requested format is not available."
)


def result(error: str = "", returncode: int = 1) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, "", error)


class YtDlpUpdateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        with patch("app.ytdlp_update.bundled_version", return_value=OLD):
            self.updater = YtDlpUpdater(self.root / "runtime")
        self.media = MediaProcessor(Settings(_env_file=None, data_dir=self.root, host="0.0.0.0"))
        self.media._updater = self.updater
        self.args = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--", URL]

    def test_audio_and_caption_downloads_reuse_only_the_current_probe_over_stdin(self):
        info = {"extractor_key": "Youtube", "formats": [{"url": "test-format-url"}], "title": "财经"}
        work = self.root / "download"
        calls = []

        def run(args, **options):
            calls.append((args, options))
            filename = "subtitle.zh.vtt" if "--write-subs" in args else "source_audio.webm"
            (work / filename).write_bytes(b"data")
            return result(returncode=0)

        with patch("app.media.subprocess.run", side_effect=run):
            self.media.download_audio(URL, work, probe_info=info)
            self.media.download_subtitle(URL, SubtitleChoice("zh", False, "中文"), work, probe_info=info)
        self.assertEqual(len(calls), 2)
        for args, options in calls:
            self.assertEqual(args[-2:], ["--load-info-json", "-"])
            self.assertNotIn("test-format-url", " ".join(args))
            self.assertEqual(json.loads(options["input"]), info)
            self.assertIsNone(options["stdin"])
        self.assertEqual(len(list(work.iterdir())), 2)

    def test_incompatible_probe_falls_back_to_normal_url_without_repeating_rate_limits(self):
        args = self.args
        info = {"extractor_key": "Youtube", "formats": [{}]}
        with patch.object(self.media, "_run_command", side_effect=[
            result("ERROR: Invalid JSON"), result(returncode=0)
        ]) as run:
            self.assertEqual(self.media._run(args, probe_info=info).returncode, 0)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.args[0][-2:], ["--", URL])
        with patch.object(self.media, "_run_command", return_value=result("HTTP Error 429")) as run:
            with self.assertRaisesRegex(MediaError, "429"):
                self.media._run(args, probe_info=info)
            run.assert_called_once()

    def test_failed_audio_download_retries_with_validated_release(self):
        work = self.root / "audio"
        calls = []

        def download(args, timeout, session, release):
            calls.append((args, release))
            if len(calls) == 1:
                return result(FORMAT_ERROR)
            (work / "source_audio.webm").write_bytes(b"audio")
            return result(returncode=0)

        def pip(*args, timeout):
            if args[0] == "index":
                return json.dumps({"latest": NEW})
            target = Path(args[args.index("--target") + 1])
            self.assertEqual(target.parent, self.root / "runtime")
            (target / "yt_dlp").mkdir()
            (target / "yt_dlp" / "__main__.py").touch()
            info = target / f"yt_dlp-{NEW}.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(f"Name: yt-dlp\nVersion: {NEW}\n", encoding="utf-8")
            return ""

        notes = []
        with patch.object(self.media, "_run_command", side_effect=download), \
             patch.object(self.updater, "_pip", side_effect=pip), \
             patch("app.ytdlp_update.subprocess.run", return_value=subprocess.CompletedProcess([], 0, NEW, "")):
            audio = self.media.download_audio(URL, work, on_update=notes.append)
        self.assertEqual(audio.read_bytes(), b"audio")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], calls[1][0])
        self.assertEqual(calls[0][1].version, OLD)
        self.assertEqual(calls[1][1].version, NEW)
        self.assertEqual(calls[1][1].command(calls[1][0])[-1], URL)
        self.assertTrue(any("检查" in message for message in notes))
        self.assertTrue(any("重试" in message for message in notes))
        with patch("app.ytdlp_update.bundled_version", return_value=OLD):
            restarted = YtDlpUpdater(self.updater.directory)
        self.assertEqual(restarted.release, self.updater.release)
        with patch("app.ytdlp_update.bundled_version", return_value="2026.12.1"):
            reinstalled = YtDlpUpdater(self.updater.directory)
        self.assertIsNone(reinstalled.release.directory)

    def test_latest_version_reports_original_problem_and_reuses_check(self):
        with patch.object(self.media, "_run_command", return_value=result(FORMAT_ERROR)) as download, \
             patch.object(self.updater, "_pip", return_value=json.dumps({"latest": OLD})) as pip:
            for _ in range(2):
                with self.assertRaisesRegex(MediaError, "更新的稳定版"):
                    self.media._run(self.args)
        pip.assert_called_once()
        self.assertEqual(download.call_count, 2)

    def test_failed_install_keeps_previous_release(self):
        previous = self.updater.release
        with patch.object(self.updater, "_pip", side_effect=[
            json.dumps({"latest": NEW}), subprocess.TimeoutExpired("pip", 120),
        ]):
            with self.assertRaisesRegex(YtDlpUpdateError, "自动更新 yt-dlp 失败"):
                self.updater.recover(previous, Mock())
        self.assertEqual(self.updater.release, previous)
        self.assertFalse(self.updater.marker.exists())
        self.assertEqual(list(self.updater.directory.iterdir()), [])

    def test_two_failed_downloads_share_one_update(self):
        older = self.updater.release
        newer = YtDlpRelease(NEW, self.root / "next")
        ready = Barrier(2, timeout=5)

        def recover():
            ready.wait()
            return self.updater.recover(older, Mock())

        with patch.object(self.updater, "_pip", return_value=json.dumps({"latest": NEW})) as check, \
             patch.object(self.updater, "_install", return_value=newer) as install, \
             ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(recover), pool.submit(recover)]
            self.assertEqual([job.result(timeout=5) for job in jobs], [newer, newer])
        check.assert_called_once()
        install.assert_called_once()

    def test_retry_does_not_loop_if_player_still_fails(self):
        with patch.object(self.media, "_run_command", return_value=result(FORMAT_ERROR)) as download, \
             patch.object(self.updater, "recover", return_value=YtDlpRelease(NEW)) as recover:
            with self.assertRaisesRegex(MediaError, "重试后仍未取得"):
                self.media._run(self.args)
        recover.assert_called_once()
        self.assertEqual(download.call_count, 2)

    def test_regular_failures_and_nonfatal_warnings_never_check_for_updates(self):
        warning = FORMAT_ERROR.splitlines()[0]
        errors = (
            "ERROR: [youtube] test: Join this channel to get access to members-only content.",
            "ERROR: [youtube] test: Sign in to confirm you're not a bot.",
            "ERROR: HTTP Error 429: Too Many Requests",
            "ERROR: HTTP Error 403: Forbidden",
        )
        with patch.object(self.updater, "recover") as recover, patch.object(self.media, "_run_command") as command:
            for error in errors:
                with self.subTest(error=error):
                    command.return_value = result(warning + "\n" + error)
                    with self.assertRaises(MediaError):
                        self.media._run(self.args)
            command.return_value = result(warning, returncode=0)
            self.assertEqual(self.media._run(self.args).returncode, 0)
            command.return_value = result(FORMAT_ERROR)
            with self.assertRaises(MediaError):
                self.media._run(["ffmpeg", "-i", "input.wav"])
        recover.assert_not_called()


if __name__ == "__main__":
    unittest.main()
