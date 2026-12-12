import json,os,sys,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app.config import Settings
from app.youtube_session import YouTubeSession,YouTubeSessionError
from app.youtube_bridge import Pairings,register_youtube_bridge
from app.media import MediaProcessor,MediaError


def sample(**updates):
    return dict(name='SAPISID',value='FAKE-SESSION-ONLY-FOR-TESTS',domain='.youtube.com',
                path='/',secure=True,hostOnly=False,expirationDate=time.time()+3600)|updates


@unittest.skipUnless(os.name=='nt','Windows local credential storage')
class YouTubeMembersTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'LOCALAPPDATA':str(self.root/'local')})
        self.env.start();self.addCleanup(self.env.stop)
        self.settings=Settings(_env_file=None,data_dir=self.root/'project/data',host='127.0.0.1')
        self.session=YouTubeSession(self.settings)

    def test_encrypted_roundtrip_scoped_temp_file_and_disconnect(self):
        self.assertFalse(self.session.status()['connected'])
        self.assertTrue(self.session.import_chrome([sample()])['connected'])
        self.assertNotIn(sample()['value'].encode(),self.session.local_file.read_bytes())
        self.assertFalse(self.session.local_file.is_relative_to(self.settings.data_dir))
        with self.session.cookie_file() as path:
            self.assertIn(sample()['value'],path.read_text())
            self.assertIn('.youtube.com',path.read_text())
        self.assertFalse(path.exists())
        self.assertFalse(self.session.disconnect()['connected'])
        self.assertFalse(self.session.local_file.exists())
        self.assertFalse(self.session.marker.exists())

    def test_rejects_other_domains_invalid_values_and_expired_login_without_echo(self):
        for cookie in [sample(domain='.google.com'),sample(domain='youtube.com.evil.invalid'),
                       sample(value='SECRET\nINJECT'),sample(expirationDate=time.time()-10),
                       sample(expirationDate=float('nan')),sample(name='PREF')]:
            with self.subTest(name=cookie['name'],domain=cookie['domain']):
                with self.assertRaises(YouTubeSessionError) as error:self.session.import_chrome([cookie])
                self.assertNotIn(cookie['value'],str(error.exception))
        self.assertFalse(self.session.local_file.exists())

    def test_bad_import_preserves_previous_connection(self):
        self.session.import_chrome([sample()])
        encrypted=self.session.local_file.read_bytes()
        with self.assertRaises(YouTubeSessionError):self.session.import_chrome([sample(domain='.example.com')])
        self.assertEqual(self.session.local_file.read_bytes(),encrypted)
        self.assertTrue(self.session.status()['connected'])

    def test_redirected_windows_directory_cross_device_rename_fallback(self):
        with patch('app.youtube_session.os.replace',side_effect=OSError(18,'Cross-device rename')):
            self.assertTrue(self.session.import_chrome([sample()])['connected'])
        self.assertNotIn(sample()['value'].encode(),self.session.local_file.read_bytes())
        self.assertEqual(sorted(p.name for p in self.session.local_directory.iterdir()),
                         ['enabled.json','youtube-session.bin'])
        self.assertTrue(self.session.status()['connected'])

    def test_expired_session_fails_before_media_command(self):
        self.session.import_chrome([sample()])
        with patch.object(YouTubeSession,'_cookies',side_effect=YouTubeSessionError('会话已过期')),patch('app.media.subprocess.run') as run:
            with self.assertRaisesRegex(MediaError,'会话已过期'):
                MediaProcessor(self.settings)._run([sys.executable,'-m','yt_dlp','--skip-download','test'])
            run.assert_not_called()

    def test_ytdlp_gets_scoped_cookie_file_then_file_is_removed(self):
        self.session.import_chrome([sample()])
        captured=[]
        def run(args,**kwargs):
            path=Path(args[args.index('--cookies')+1]);captured.append(path)
            self.assertTrue(path.is_file())
            self.assertIn('.youtube.com',path.read_text())
            return SimpleNamespace(returncode=0,stdout='{}',stderr='')
        with patch('app.media.subprocess.run',side_effect=run):
            MediaProcessor(self.settings)._run([sys.executable,'-m','yt_dlp','--skip-download','test'])
        self.assertFalse(captured[0].exists())

    def test_members_error_has_actionable_connection_instructions(self):
        result=SimpleNamespace(returncode=1,stdout='',stderr='ERROR: Join this channel to get access to members-only content')
        with patch('app.media.subprocess.run',return_value=result):
            with self.assertRaisesRegex(MediaError,'YouTube 连接'):
                MediaProcessor(self.settings)._run([sys.executable,'-m','yt_dlp','test'])

    def test_pairing_origin_single_use_and_no_cookie_response(self):
        app=FastAPI();register_youtube_bridge(app,self.session)
        with TestClient(app,base_url='http://127.0.0.1:8000') as client:
            self.assertEqual(client.post('/api/youtube/pair',headers={'Origin':'https://evil.invalid'}).status_code,403)
            self.assertEqual(client.post('/api/youtube/pair',headers={'Host':'evil.invalid:8000'}).status_code,403)
            token=client.post('/api/youtube/pair').json()['token']
            body={'token':token,'cookies':[sample()]}
            response=client.post('/api/youtube/chrome-session',content=json.dumps(body),headers={'Content-Type':'text/plain','Origin':'chrome-extension://'+'a'*32})
            self.assertEqual(response.status_code,200)
            self.assertTrue(response.json()['connected'])
            self.assertNotIn(sample()['value'],response.text)
            self.assertEqual(client.post('/api/youtube/chrome-session',json=body).status_code,403)
            token=client.post('/api/youtube/pair').json()['token']
            bad=client.post('/api/youtube/chrome-session',json={'token':token,'cookies':[sample(value='NEVER_ECHO\nVALUE')]})
            self.assertEqual(bad.status_code,409)
            self.assertNotIn('NEVER_ECHO',bad.text)
            self.assertEqual(client.post('/api/youtube/chrome-session',content=b'x'*524289).status_code,413)
            self.assertEqual(client.get('/youtube-connect/').status_code,200)


class PairingTests(unittest.TestCase):
    def test_expiration_replay_and_bounded_pending_requests(self):
        pairs=Pairings()
        with patch('app.youtube_bridge.time.monotonic',return_value=100):token=pairs.issue()
        with patch('app.youtube_bridge.time.monotonic',return_value=401):self.assertFalse(pairs.consume(token))
        token=pairs.issue();self.assertTrue(pairs.consume(token));self.assertFalse(pairs.consume(token))
        for _ in range(20):pairs.issue()
        self.assertEqual(len(pairs.pending),4)


if __name__=='__main__':unittest.main()
