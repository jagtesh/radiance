"""Explicit DFlash deployment modes; defaults do not change model metadata."""
DEFAULT_MODE = 'df16'
MODES = {
    'df8': (7, False, 0),
    'df16': (15, False, 0),
    'ngram8': (7, True, 7),
    'ngram16': (7, True, 15),
    'ngram16-df16': (15, True, 15),
}
MODE_OPTIONS = {'--dflash-mode', '--dflash-tree-nodes', '--num-speculative-tokens',
                '--draft-ngram-first', '--draft-ngram-max', '--draft-window'}


def flags(mode):
    depth, cascade, capacity = MODES[mode]
    return ['--num-speculative-tokens', str(depth), '--draft-ngram-first',
            'on' if cascade else 'off', '--draft-ngram-max', str(capacity),
            '--draft-window', 'fixed']


def configure(command, mode):
    result = []
    i = 0
    while i < len(command):
        if command[i] in MODE_OPTIONS:
            if i + 1 == len(command):
                raise ValueError('missing argument for ' + command[i])
            i += 2
        else:
            result.append(command[i])
            i += 1
    return result + flags(mode)
