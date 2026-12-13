"""Pinned g10 point model; explicit CLI/API, no service or latest-model mutation."""
import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'models/g10-frozen'
SEEDS = (1751401, 1751402, 1751403)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    manifest = json.loads((BUNDLE / 'manifest.json').read_text())
    files = {ROOT / p: h for p, h in manifest['runtime_files'].items()}
    for row in manifest['models'].values():
        files[BUNDLE / row['margin']] = row['sha256']
        files[BUNDLE / row['policy']] = row['policy_sha256']
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError(f'frozen file changed: {path}')
    import torch
    import numpy
    if torch.__version__ != manifest['dependencies']['torch'] or numpy.__version__ != manifest['dependencies']['numpy']:
        raise ValueError('Use the Torch/NumPy versions recorded in the manifest')
    return manifest


def load(seed=1751401, backend='native'):
    if seed not in SEEDS or backend not in ('native', 'python'):
        raise ValueError('Unknown frozen seed or backend')
    manifest = verify()
    if backend == 'native':
        from .ppo_native import library
        if library() is None:
            raise RuntimeError('Build local backend first: python -m blokus.ppo_native build')
    from .ppo_policy import PPOAgent
    from .margin_network import NetworkEvaluator
    row = manifest['models'][str(seed)]
    return (PPOAgent(seed, 'cpu', checkpoint=BUNDLE / row['policy'], backend=backend),
            NetworkEvaluator(BUNDLE / row['margin']))


def search(pair, budget=500):
    from .choice_search import ChoiceSearch
    if budget not in (100, 500, 2000):
        raise ValueError('Budget must be 100, 500 or 2000 ms')
    return ChoiceSearch(pair[0], budget, 8, 6, value_evaluator=pair[1])


def info(seed=1751401):
    m = json.loads((BUNDLE / 'manifest.json').read_text())
    row = m['models'][str(seed)]
    return dict(id='g10-frozen', generation=10, seed=seed, sha256=row['sha256'],
                policy_sha256=row['policy_sha256'], manifest_sha256=sha(BUNDLE / 'manifest.json'),
                width=8, max_depth=6, komi_second=4, unit='komi-adjusted mover points')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('verify', 'smoke', 'play'))
    parser.add_argument('--seed', type=int, choices=SEEDS, default=1751401)
    parser.add_argument('--backend', choices=('native', 'python'), default='native')
    parser.add_argument('--budget-ms', type=int, choices=(100, 500, 2000), default=500)
    parser.add_argument('--human-seat', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    verify()
    if args.command == 'verify':
        print(json.dumps(info(args.seed), ensure_ascii=False)); return
    from .engine import State, legal_moves, play
    pair = load(args.seed, args.backend)
    agent = search(pair, args.budget_ms)
    state = State(); rng = random.Random(1)
    if args.command == 'smoke':
        move = agent.act(state, rng)
        assert move in [q.move for q in legal_moves(state)]
        print(json.dumps(dict(model=info(args.seed), backend=args.backend,
                              point_prediction=pair[1](state), move=[move.piece, move.orientation, move.row, move.col], stats=agent.stats)))
        return
    print(json.dumps(info(args.seed), ensure_ascii=False))
    print('後手+4点。500ms既定 / 幅8 / 最大6ply。NNの予測点差はコミ適用済みです。')
    while not state.done:
        moves = legal_moves(state)
        if not moves:
            move = None
        elif state.turn == args.human_seat:
            for i, q in enumerate(moves):
                print(i, q.move)
            while True:
                try:
                    index = int(input('合法手番号: '))
                    if 0 <= index < len(moves): break
                except ValueError:
                    pass
            move = moves[index].move
        else:
            move = agent.act(state, rng)
            print('AI:', move, '完成深さ:', agent.stats['depth'])
        play(state, move, validate=True)
        print('生スコア:', state.score(0), state.score(1))
    margin = state.score(0) - state.score(1) - 4
    print('コミ後:', '引分' if margin == 0 else '先手勝ち' if margin > 0 else '後手勝ち', '先手点差', margin)


if __name__ == '__main__':
    main()
