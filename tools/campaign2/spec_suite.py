#!/usr/bin/env python3
"""Speculation on/off, per prompt class, on this box.

The D5 and adaptive-speculation cards both ask the same question of the live server: does MTP
speculation decode *this kind of text* faster than plain decode, and is the served output the same
tokens? This script answers it with a per-class interleaved A/B:

  * one server per (arm, repetition), arms alternating A/B/A/B/A/B so a drift in the box charges
    both arms equally;
  * `--temperature 0` compares the emitted token ids between arms (they must be identical -- a
    served byte that differs is a bug, not a measurement);
  * `--temperature 1` cannot compare ids (the sampler draws differently on purpose); it reports the
    rate and the acceptance, and the distributional exactness is `tests/sampling_test.cpp`'s job;
  * `usage.draft_tokens` / `draft_tokens_accepted` are the server's own counts, so the acceptance
    rate is measured by the thing that serves.

Usage:
  spec_suite.py --gufo /work/ext-hip-0381/gufo --extension-dir DIR --model MODEL.gguf \\
                --temperature 0 --reps 3 [--port 8151] [--max-tokens 128] [--json OUT]

`--arm-a` / `--arm-b` are `VAR=VAL,VAR=VAL` strings; arm A defaults to speculation off and arm B to
speculation on with the adaptive switch.
"""
import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

PROMPTS = [
    ('coding', 'Write a Python function that merges two sorted lists into one.'),
    ('english-prose', 'Describe the water cycle in three sentences.'),
    ('french-prose', "Explique en francais, en trois phrases, pourquoi l'herbe est verte."),
    ('mathematics', 'Prove that the sum of the first n odd numbers is n squared.'),
    ('json', 'Emit a JSON object with the keys name, age and city for a fictional person.'),
    ('tool-call', 'Call the weather tool for Paris and then report the temperature in one line.'),
    ('long-context',
     'Here is one fact about the red fox. ' * 24 +
     'Using the repeated sentences above, say what the fox is.'),
    ('repetitive', 'List the numbers from one to forty, separated by commas.'),
]

SYSTEM = 'detailed thinking off'


def wait_ready(port, proc, log, timeout=240.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError('server exited:\n' + log.read_text()[-2000:])
        try:
            with urlopen(f'http://127.0.0.1:{port}/ready', timeout=2):
                return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError('server did not become ready')


def ask(port, model, prompt, temperature, max_tokens, seed=None):
    body = {
        'model': model,
        'messages': [{'role': 'system', 'content': SYSTEM},
                     {'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens,
        'temperature': temperature,
    }
    if seed is not None:
        body['seed'] = seed
    request = Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                      data=json.dumps(body).encode(),
                      headers={'content-type': 'application/json'})
    started = time.time()
    with urlopen(request, timeout=600) as response:
        payload = json.loads(response.read())
    elapsed = time.time() - started
    usage = payload.get('usage', {})
    completion = usage.get('completion_tokens') or 0
    return {
        'seconds': elapsed,
        'completion_tokens': completion,
        'rate': completion / elapsed if elapsed > 0 else 0.0,
        'draft_tokens': usage.get('draft_tokens'),
        'draft_accepted': usage.get('draft_tokens_accepted'),
        'content': payload['choices'][0]['message'].get('content', ''),
    }


def run_arm(args, env, prompts, seed_base):
    results = {}
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory, 'serve.log')
        with log.open('w') as output:
            proc = subprocess.Popen(
                [args.gufo, 'serve', 'llm', '--model', args.model, '--port', str(args.port),
                 '--sessions', '1', '--max-connections', '4', '--context', str(args.context),
                 '--max-tokens', str(args.max_tokens)],
                stdout=output, stderr=subprocess.STDOUT,
                env={**os.environ, **env, 'GUFO_EXTENSIONS_DIR': args.extension_dir})
        try:
            wait_ready(args.port, proc, log)
            # one warm-up request, so the first measured prompt does not pay the first-touch cost
            ask(args.port, args.model, 'Say hello.', args.temperature, 8)
            for name, prompt in prompts:
                results[name] = ask(args.port, args.model, prompt, args.temperature,
                                    args.max_tokens, seed=seed_base)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(2)
    return results


def parse_arm(text, fallback):
    if not text:
        return fallback
    env = {}
    for item in text.split(','):
        if not item:
            continue
        key, _, value = item.partition('=')
        env[key.strip()] = value.strip()
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gufo', default='/work/ext-hip-0381/gufo')
    parser.add_argument('--extension-dir', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', type=int, default=8151)
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--arm-a', default='')
    parser.add_argument('--arm-b', default='LING3_SPEC_DRAFTS=1,LING3_SPEC_ADAPTIVE=1')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--json', default=None)
    args = parser.parse_args()

    arm_a = parse_arm(args.arm_a, {'LING3_SPEC_DRAFTS': '0'})
    arm_b = parse_arm(args.arm_b, {'LING3_SPEC_DRAFTS': '1', 'LING3_SPEC_ADAPTIVE': '1'})
    runs = {'A': [], 'B': []}
    prompts = PROMPTS[:]
    for rep in range(args.reps):
        for arm, env in (('A', arm_a), ('B', arm_b)):
            seed = args.seed + rep if args.temperature > 0 else None
            runs[arm].append(run_arm(args, env, prompts, seed))
            print(f'  rep {rep + 1} arm {arm} done', flush=True)

    def median_rate(arm, name):
        return statistics.median(run[name]['rate'] for run in runs[arm])

    print(f'\ntemperature {args.temperature}, {args.reps} interleaved reps, '
          f'max_tokens {args.max_tokens}')
    print(f'{"class":16s} {"A tok/s":>9s} {"B tok/s":>9s} {"delta":>8s} '
          f'{"accepted":>9s} {"drafted":>8s} {"tokens":>7s} {"ids":>6s}')
    totals = {'A': [], 'B': []}
    identical_all = True
    for name, _ in prompts:
        a = median_rate('A', name)
        b = median_rate('B', name)
        totals['A'].append(a)
        totals['B'].append(b)
        accepted = sum(run[name]['draft_accepted'] or 0 for run in runs['B'])
        drafted = sum(run[name]['draft_tokens'] or 0 for run in runs['B'])
        tokens = sum(run[name]['completion_tokens'] for run in runs['B'])
        same = all(run[name]['content'] == runs['A'][0][name]['content'] for run in runs['B'])
        identical_all = identical_all and same
        share = 100.0 * accepted / drafted if drafted else 0.0
        print(f'{name:16s} {a:9.2f} {b:9.2f} {100.0 * (b - a) / a:+7.1f}% '
              f'{share:8.1f}% {drafted:8d} {tokens:7d} {"same" if same else "DIFF":>6s}')
    a = statistics.median(totals['A'])
    b = statistics.median(totals['B'])
    print(f'{"median":16s} {a:9.2f} {b:9.2f} {100.0 * (b - a) / a:+7.1f}%')
    if args.temperature == 0:
        verdict = 'identical' if identical_all else 'DIFFERENT'
        print(f'served content across arms: {verdict}')
    if args.json:
        Path(args.json).write_text(json.dumps({'runs': runs, 'arm_a': arm_a, 'arm_b': arm_b},
                                              indent=1))
        print(f'wrote {args.json}')
    return 0 if (args.temperature > 0 or identical_all) else 1


if __name__ == '__main__':
    raise SystemExit(main())
