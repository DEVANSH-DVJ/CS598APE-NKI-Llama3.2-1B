# First 16 words of each greedy reply, configs grouped by opening.
import common

if __name__ == '__main__':
    common.args()
    with open(common.path('replies.txt')) as f:
        blocks = f.read().split('\n\n')

    # prompt -> opening -> runs that gave it
    openings, run = {}, None
    for block in blocks:
        lines = block.strip().split('\n')
        # a run starts with its header: == config batch B context S
        while lines and lines[0].startswith('== '):
            words = lines.pop(0).split()
            run = f'{common.label(words[-5])} b{words[-3]} s{words[-1]}'
        if not lines or not lines[0].startswith('> '):
            continue
        prompt, reply = lines[0][2:], ' '.join(' '.join(lines[1:]).split()[:16])
        openings.setdefault(prompt, {}).setdefault(reply, []).append(run)

    table = [['prompt', 'runs', 'opening']]
    for prompt, replies in openings.items():
        for reply, runs in replies.items():
            table.append([prompt, '; '.join(runs), reply])
    common.table('table-5-responses', table)
