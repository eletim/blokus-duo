"""Local browser game: python -m blokus.web_play."""
import argparse
import copy
import json
import random
import os
from .game_archive import Archive, identity, now, record
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .engine import State, Move, ORIENTS, START, cells_of, legal_moves, play
from .ppo_search import SearchAgent
from .ppo_search_deeper import DeepSearch


class Games:
    def __init__(self, bot, linear_factory=None, archive=None, metadata=None, record_kind="human", test_token=None, gen4_factory=None, g10_factory=None):
        self.archive = archive
        self.metadata = metadata or {}
        self.record_kind = record_kind
        self.test_token = test_token
        self.bot = bot
        self.linear_factory = linear_factory
        self.gen4_factory = gen4_factory
        self.g10_factory = g10_factory
        self.games = {}
        self.lock = threading.RLock()
        self.worker = ThreadPoolExecutor(max_workers=1)

    def create(self, seat, mode, budget, test=False):
        if type(seat) is not int or seat not in (0, 1) or mode not in ('policy', 'search', 'deep', 'linear', 'gen4', 'g10-frozen') or type(budget) is not int or budget not in (100, 500, 2000):
            raise ValueError('対局設定が不正です')
        if mode in ('deep', 'gen4') and budget != 500:
            raise ValueError('深い先読みは500msを指定してください')
        if mode == 'g10-frozen' and self.g10_factory is None:
            raise ValueError('g10 frozenを利用できません')
        if mode == 'gen4' and self.gen4_factory is None:
            raise ValueError('gen4を利用できません')
        if mode == 'linear' and self.linear_factory is None:
            raise ValueError('非NN AIを利用できません')
        if mode == 'linear':
            budget = 100
        with self.lock:
            # Bounded local sessions; evict only inactive old sessions.
            for key, g in list(self.games.items()):
                if time.monotonic()-g['touched'] > 3600 and not g['busy']:
                    del self.games[key]
            if len(self.games) >= 32:
                raise ValueError('対局数が上限です。サーバーを再起動してください')
            key = secrets.token_urlsafe(24)
            self.games[key] = dict(state=State(), seat=seat, mode=mode, budget=budget, komi=4 if mode=='g10-frozen' else 0, metadata=copy.deepcopy(self.metadata), started_at=now(), kind="test" if test else self.record_kind, saved_revision=None, save_error=False, history=[], move_stats=[], busy=False, error=None, stats={}, touched=time.monotonic(), rng=random.Random(1))
            self.persist(key)
            self.advance(key)
            return self.snapshot(key)

    def persist(self, key):
        g = self.games[key]
        if self.archive is None: return
        try:
            self.archive.save(record(key, g, g.get('metadata', self.metadata)))
            g["saved_revision"] = len(g["history"])
            g["save_error"] = False
        except Exception as error:
            g["save_error"] = True
            print(f"Archive write failed: {type(error).__name__}", flush=True)

    def advance(self, key):
        g = self.games[key]
        s = g['state']
        # Automatic forced passes, including the human seat.
        while not s.done and not legal_moves(s):
            play(s, None, validate=False)
            g['history'].append(None)
            g['move_stats'].append(dict(forced_pass=True, elapsed_ms=0))
            self.persist(key)
        if not s.done and s.turn != g['seat'] and not g['busy']:
            g['busy'] = True
            self.worker.submit(self.think, key, copy.deepcopy(s))

    def think(self, key, state):
        g = None
        try:
            with self.lock:
                g = self.games[key]
                revision = len(g['history'])
            agent = self.g10_factory(g['budget']) if g['mode']=='g10-frozen' else self.gen4_factory() if g['mode']=='gen4' else self.linear_factory() if g['mode']=='linear' else DeepSearch(self.bot, budget_ms=500, width=4, max_depth=6) if g['mode']=='deep' else SearchAgent(self.bot, g['budget']) if g['mode']=='search' else self.bot
            start = time.perf_counter()
            move = agent.act(state, g['rng'])
            elapsed = (time.perf_counter()-start)*1000
            if g['mode'] == 'linear':
                detail = agent.stats[-1]
                stats = dict(elapsed_ms=elapsed, depth=detail.get('depth', 0), fallback=detail.get('fallback', False), target_complete=detail.get('target_complete', True))
            else:
                stats = copy.deepcopy(agent.stats) if g['mode'] in ('search', 'deep', 'gen4', 'g10-frozen') else dict(elapsed_ms=elapsed)
                if g['mode']=='g10-frozen':
                    stats.update(player=state.turn,unit='points')
                else:
                    stats.pop('root_scores', None)
                stats['elapsed_ms'] = elapsed
            with self.lock:
                if self.games.get(key) is not g or len(g['history']) != revision or g['state'] != state:
                    return  # Never apply a result to a replaced/advanced session.
                play(g['state'], move, validate=True)
                g['history'].append(None if move is None else [move.piece, move.orientation, move.row, move.col])
                g['move_stats'].append(copy.deepcopy(stats))
                g['stats'] = stats
                g['busy'] = False
                self.persist(key)
                self.advance(key)
        except Exception as error:
            with self.lock:
                if g is not None and self.games.get(key) is g:
                    g['busy'] = False
                    g['error'] = str(error)

    def restore(self,key):
        if key in self.games:return
        if self.archive is None:raise KeyError(key)
        r=self.archive.get(key);v=r['state'];state=State(**v)
        meta=dict(code_version=r['code_version'],model_hashes={r['generation']:r['model_sha256']},g10_frozen=r.get('frozen_model'))
        if r.get('model_components'):
            c=r['model_components'];meta['model_hashes'].update({'gen3':c.get('policy_sha256'),'gen4-manifest':c.get('manifest_sha256'),'gen4':c.get('value_sha256')})
        self.games[key]=dict(state=state,seat=r['human_seat'],mode=r['mode'],budget=r['budget_ms'],komi=r['rules'].get('komi_second',0),metadata=meta,started_at=r['started_at'],kind=r['kind'],saved_revision=r['revision'],save_error=False,history=[x['move'] for x in r['moves']],move_stats=[x.get('stats') for x in r['moves']],busy=False,error=None,stats={},touched=time.monotonic(),rng=random.Random(1))
        if not state.done:self.advance(key)

    def move(self, key, revision, values):
        with self.lock:
            self.restore(key)
            g = self.games[key]
            if g['busy'] or g['error'] or g['state'].turn != g['seat'] or revision != len(g['history']):
                raise ValueError('盤面が更新されています。表示を更新してください')
            if not isinstance(values, list) or len(values)!=4 or any(type(v) is not int for v in values):
                raise ValueError('配置が不正です')
            move = Move(*values)
            play(g['state'], move, validate=True)
            g['history'].append(list(values))
            g['move_stats'].append(None)
            self.persist(key)
            self.advance(key)
            return self.snapshot(key)

    def snapshot(self, key):
        with self.lock:
            self.restore(key)
            g = self.games[key]
            g['touched'] = time.monotonic()
            s = g['state']
            qs = legal_moves(s) if s.turn==g['seat'] and not g['busy'] else []
            return dict(id=key, archive=dict(enabled=self.archive is not None, saved_revision=g['saved_revision'], failed=g['save_error'], kind=g['kind']), revision=len(g['history']), boards=[list(cells_of(b)) for b in s.boards], remaining=[[i for i in range(21) if s.remaining[p]>>i&1] for p in (0,1)], scores=[s.score(p) for p in (0,1)], turn=s.turn, seat=g['seat'], done=s.done, busy=g['busy'], error=g['error'], mode=g['mode'], budget=g['budget'], komi=g.get('komi',0), adjusted_scores=[s.score(0),s.score(1)+g.get('komi',0)], model_sha256=g.get('metadata',self.metadata).get('model_hashes',{}).get('g10-frozen' if g['mode']=='g10-frozen' else g['mode']), generation='g10-frozen' if g['mode']=='g10-frozen' else 'linear-L' if g['mode']=='linear' else 'gen4' if g['mode']=='gen4' else 'gen3', model_seed=3101 if g['mode']=='linear' else 1751401, stats=g['stats'], legal=[[q.move.piece,q.move.orientation,q.move.row,q.move.col] for q in qs], history=copy.deepcopy(g['history']), move_stats=copy.deepcopy(g['move_stats']))


def handler(games):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/':
                data = Path(__file__).with_name('web_play.html').read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == '/api/main-model':
                from .g10_frozen import info
                self.reply(200,dict(main=info(),latest_training='g20',comparison='gen4',budget_ms=500,allowed_budget_ms=[100,500,2000],width=8,max_depth=6,komi_second=4))
            elif self.path == '/api/pieces':
                self.reply(200, dict(pieces=ORIENTS, starts=START))
            elif self.path.startswith('/api/game/'):
                try:
                    self.reply(200, games.snapshot(self.path.split('/')[-1]))
                except KeyError:
                    self.reply(404, dict(error='対局が見つかりません'))
            else:
                self.reply(404, dict(error='not found'))

        def do_POST(self):
            # JSON-only requests with same-origin checks; no CORS.
            origin = self.headers.get('Origin')
            if origin and origin != 'http://' + self.headers.get('Host', ''):
                self.reply(403, dict(error='origin mismatch')); return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 8192 or self.headers.get('Content-Type','').split(';')[0]!='application/json':
                    raise ValueError('invalid request')
                body = json.loads(self.rfile.read(length))
                if self.path == '/api/new':
                    result = games.create(body['seat'], body['mode'], body['budget'], test=bool(games.test_token and secrets.compare_digest(self.headers.get('X-Blokus-Test-Token', ''), games.test_token)))
                elif self.path == '/api/move':
                    result = games.move(body['id'], body['revision'], body['move'])
                else:
                    self.reply(404, dict(error='not found')); return
                self.reply(200, result)
            except (ValueError, KeyError, TypeError) as error:
                self.reply(400, dict(error=str(error)))
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--device', choices=['cpu','cuda','auto'], default='cpu')
    parser.add_argument('--data-dir', default=os.environ.get('BLOKUS_DATA_DIR', str(Path.home()/'.local/share/blokus-web')))
    parser.add_argument('--record-kind', choices=['human','test'], default='human')
    args = parser.parse_args()
    import torch
    from .ppo_policy import PPOAgent
    torch.set_num_threads(1)
    from .linear_inference import load_search, make_search
    load_start = time.perf_counter()
    bot = PPOAgent(device=args.device, backend='auto')
    linear = load_search()
    from .gen4 import load as load_gen4, search as gen4_search
    gen4_pair = load_gen4()
    from .g10_frozen import load as load_g10, search as g10_search, info as g10_info
    g10_pair=load_g10()
    print(f'Model load: {(time.perf_counter()-load_start)*1000:.1f} ms', flush=True)
    # Load/feature initialization is done before accepting games; log cold cost.
    for name, agent in [('gen3', bot), ('linear-L', linear), ('gen4', gen4_search(gen4_pair))]:
        begin = time.perf_counter()
        agent.act(State(), random.Random(0))
        if name == 'linear-L':
            agent.agent.value(State())
        print(f'Warmup {name}: {(time.perf_counter()-begin)*1000:.1f} ms', flush=True)
    meta=identity();meta['model_hashes']['g10-frozen']=g10_info()['sha256'];meta['g10_frozen']=g10_info()
    games = Games(bot, lambda: make_search(linear.agent), Archive(args.data_dir), meta, args.record_kind, os.environ.get('BLOKUS_TEST_TOKEN'), gen4_factory=lambda: gen4_search(gen4_pair), g10_factory=lambda budget:g10_search(g10_pair,budget))
    server = ThreadingHTTPServer((args.host, args.port), handler(games))
    print(f'Blokus: http://{args.host}:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        games.worker.shutdown(wait=True)

if __name__ == '__main__':
    main()
