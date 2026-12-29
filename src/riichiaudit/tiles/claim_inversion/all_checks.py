"""All exact checks of the claim rule in one command.  No game records and no downloads.

    python -m riichiaudit.tiles.claim_inversion.all_checks --jobs 4
"""
import argparse
import subprocess
import sys


def examples():
    from riichiaudit.tiles.claim_inversion.read import ask
    from riichiaudit.tiles.claim_inversion.rule import analyze
    r = analyze(2, ['4m', '6m'], '5m', '8m', '4m')
    assert r['requires_prior_tenpai'] == ['4m'] and not r['requires_completion_on_called_tile']
    assert r['4m']['local_history'] == 'only_prior'
    r = analyze(2, ['4m', '6m'], '5m', '7m', '4m')
    assert r['requires_completion_on_called_tile'] == ['4m']
    assert analyze(1, ['2m', '2m'], '2m', '3m')['requires_prior_tenpai'] == ['1m', '2m']
    assert analyze(3, ['1m', '3m'], '2m', '1m', '3m')['3m']['first_requires_four'] == ['1m']
    assert analyze(2, ['2m', '3m'], '1m', '2m', '3m')['3m']['first_requires_four'] == ['2m', '5m']
    assert '3 hands remain' in ask(2, '46m', '5m', '8p', '7s')
    assert '0 hands remain' in ask(2, '46m', '5m', '8p', '7s', ['0m'])
    assert '3 hands remain' in ask(2, '23m', '1m', '8p', '7s', ['1m'])
    assert 'must not have been tenpai' in ask(3, '46m', '5m', '8p', '7s')
    assert 'must not have been tenpai' in ask(2, '46m', '5m', '8p', 'N')
    assert 'furiten' in ask(2, '46m', '5m', '8p', '8p')
    for invalid in [(2, '46m', '5m', '5m', '7m'), (2, '23m', '1m', '4m', '7m'), (2, '46m', '5m', '8p', '7s', ['5m']*4)]:
        try:
            ask(*invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(invalid)
    print('Worked examples, extensions, kuikae and impossible counts passed.', flush=True)


def main(argv=None):
    if not __debug__:
        raise SystemExit('Run without -O')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--jobs', type=int, default=1, choices=range(1, 5))
    args = ap.parse_args(argv)
    for task in ('verify', 'converse', 'check_cross'):
        print('Checking', task, flush=True)
        cmd = [sys.executable, '-m', 'riichiaudit.tiles.claim_inversion.'+task]
        if task == 'verify':
            cmd += ['--jobs', str(args.jobs)]
        subprocess.run(cmd, check=True)
    examples()
    print('All exact checks completed.')


if __name__ == '__main__':
    main()
