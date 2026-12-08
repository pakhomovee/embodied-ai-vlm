import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen
from http.server import ThreadingHTTPServer
from craftax_rl.block_replay import EpisodeReplay
from craftax_rl.viewer import Handler


class BlockViewerTests(unittest.TestCase):
    def test_episode_api_and_frames_survive_block_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); run = root / 'block-test'; run.mkdir()
            replay = EpisodeReplay(run, 0, 0, 1, 'rules')
            (run/'status.json').write_text(json.dumps(dict(phase='updating',version=1,time=1)))
            row = dict(episode_return=1., penalty=0., version=0, action='DO', valid=True,
                       reward=1., new_achievements=['COLLECT_WOOD'], thinking='', answer='{"action":"DO"}')
            replay.append(b'frame0', b'frame1', row, ['COLLECT_WOOD'], {}, {})
            replay.append(b'frame1', b'frame2', row | dict(version=1), ['COLLECT_WOOD'], {}, {})
            replay.finish('training_complete')
            # Unrelated directories must not crowd episodes out of the listing.
            for i in range(401): (run / f'z-training-block-{i:04d}').mkdir()
            with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
                server.runs = root
                thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
                base = f'http://127.0.0.1:{server.server_port}'
                def get(path):
                    with urlopen(base+path) as response: return response.read()
                try:
                    listing = json.loads(get('/api/runs?run=block-test'))
                    self.assertEqual(len(listing[0]['episodes']), 1)
                    episode = replay.directory.name
                    result = json.loads(get('/api/episode/block-test/'+episode))
                    self.assertEqual([r['step'] for r in result['steps']], [0, 1])
                    self.assertEqual(result['meta']['final_frame'], '000002.png')
                    self.assertEqual(get('/frames/block-test/'+episode+'/000002.png'), b'frame2')
                    self.assertIsNone(result['live'])
                    self.assertEqual(result['training']['phase'], 'updating')
                finally:
                    server.shutdown(); thread.join()
