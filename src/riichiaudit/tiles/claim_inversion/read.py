"""One question from the command line, for example:

    python -m riichiaudit.tiles.claim_inversion.read 2 46m 5m 8p 7s --seen 5m
"""
from __future__ import annotations
import argparse
from riichiaudit.tiles.claim_inversion import rule, crossing

def ask(number,used,c,d,x,seen=(),river=()):
    if len(used)!=3 or used[2] not in 'mps':
        if used[:1]==used and used in 'ESWNPFC':
            u=[used,used]
        else:
            raise ValueError('Write the two tiles used as 46m or 22p; for a pon of an honour write one letter, e.g. P')
    else:
        u=[t+used[2]for t in used[:2]]
    a,b=sorted(map(rule.tile,u))
    c,d,x=map(rule.tile,(c,d,x))
    seen=tuple(map(rule.tile,seen))
    river=tuple(map(rule.tile,river))
    name=rule.TILES[x]
    r=rule.analyze(number,u,rule.TILES[c],rule.TILES[d],name)
    msg=['This looks only at the discard right after this claim; furiten is excluded from the local shape and that discard.',
         'If they were not tenpai before the claim, these tiles can also be excluded: '+(', '.join(r['requires_prior_tenpai']) or 'none')+'.']
    q=r[name]
    branch=q['local_history']
    msg.append({
        'excluded':'Tile counts or furiten alone already exclude a ron on '+name+'.',
        'only_prior':'To win on '+name+' they must have been tenpai before this claim.',
        'only_new':'To win on '+name+' they must not have been tenpai before this claim.',
        'either':'If they can win on '+name+', this action alone allows both: tenpai before it, or only now.'
        }[branch])
    if q['called_tile_completes_before']:
        msg.append('The claimed tile would then already have completed the hand; whether it could be won also depends on yaku and furiten.')
    if q['first_requires_four']:
        msg.append('If tenpai only now, the hand before the claim held four copies of each of: '+', '.join(q['first_requires_four'])+'.')
    for key,label in [('prior_tenpai_example','Example, tenpai before the claim'),('first_tenpai_example','Example, tenpai only now')]:
        if key in q:
            z=q[key]
            msg.append(label+' (no other visible tiles assumed)\n  '+z['before']+', waiting on '+(z['previous_wait'] or 'nothing')+
                       '\n  → '+z['after']+', waiting on '+z['current_wait'])
    if number==2 and a!=b and len({crossing.component(t) for t in (a,d,x)})==3:
        if x not in seen:
            seen+=(x,)
        answers=crossing.solve(a,b,c,d,x,seen,river)
        msg.append('With the visible tiles given, '+str(len(answers))+' hands remain that were tenpai before the chi.')
        for row in answers:
            msg.append('  '+row['after']+', waiting on '+row['wait_before_and_after']+' before and after')
        msg.append('This counts only hands tenpai before the chi; even with none left, a hand that became tenpai now is still possible.')
    elif seen or river:
        raise ValueError('--seen and --river only apply to a chi as second meld with the chi, the discard and the tile asked in three different suits.')
    msg.append('No playing frequencies are used: the examples show shapes, not probabilities or advice.')
    return '\n'.join(msg)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('number',type=int,help='which open meld this is, 1 to 4 (no kans)')
    p.add_argument('used',help='the two tiles used from the hand, e.g. 46m, 22m or P')
    for k,h in [('c','the claimed tile'),('d','the discard that follows'),('x','the tile asked about')]:
        p.add_argument(k,help=h)
    p.add_argument('--seen',nargs='*',default=[],help='other visible tiles one by one; one copy of the tile asked is assumed')
    p.add_argument('--river',nargs='*',default=[],help='earlier discards of that opponent one by one, not repeated in --seen')
    try:
        print(ask(**vars(p.parse_args())))
    except ValueError as e:
        p.error(str(e))
