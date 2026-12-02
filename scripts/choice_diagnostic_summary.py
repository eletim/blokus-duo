"""Compare saved same-state decisions without running any further search."""
import json
from pathlib import Path


def comparison(rows, candidate, reference):
    changed = omitted = available = 0
    for row in rows:
        a, b = row['runs'][candidate], row['runs'][reference]
        changed += a['move'] != b['move']
        # A timeout before root construction is unknown, not evidence of omission.
        roots = a['stats'].get('root_moves')
        if roots is not None and b['move'] is not None:
            available += 1
            omitted += b['move'] not in roots
    return dict(positions=len(rows),groups=len({r['group'] for r in rows}),
                changed=changed,changed_rate=changed/len(rows) if rows else None,
                root_sets_available=available,reference_move_omitted=omitted,
                omission_rate=omitted/available if available else None,
                meaning='Reference choice is not proven optimal; omission concerns root candidates only.')


def summarize(diagnostic):
    rows = diagnostic['rows']
    if len(rows) != 64 or len({r['group'] for r in rows}) != 64:
        raise ValueError('Expected 64 independent saved opening groups')
    configs = set(rows[0]['runs'])
    if any(set(r['runs']) != configs for r in rows):
        raise ValueError('Incomplete same-state comparison')
    long = [c for c in configs if c.endswith('-2000ms')]
    if len(long) != 1:
        raise ValueError('Expected one separate longer-budget diagnostic')
    main = sorted(configs-set(long))
    if len(main) != 6 or 'margin-w4' not in main:
        raise ValueError('Expected six main configurations')
    return dict(positions=64,seed=1751401,
                main_500ms={c:comparison(rows,c,'margin-w4') for c in main},
                root_candidate_diagnostics={c:comparison(rows,c,c.split('-w')[0]+'-w16') for c in main},
                separate_2000ms_reference={c:comparison(rows,c,long[0]) for c in main},
                limitations='Validation openings, one seed. Different choices and omitted reference choices do not establish better moves. The 2000ms reference is not part of the equal-time match comparison.')


if __name__ == '__main__':
    root=Path('artifacts/komi4-choice')
    result=summarize(json.loads((root/'diagnostic.json').read_text()))
    target=root/'diagnostic-summary.json'
    temporary=target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    temporary.replace(target)
