"""Frozen input and reward interfaces for the paired Countdown study."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT.parent / 'v0.4' / 'code'
sys.path.append(str(LEGACY))
from build_data import MODELS, digest, encode, record, rows, sha
from countdown import PROMPT, score

SYSTEM = ('You are a helpful assistant. You first thinks about the reasoning process in the mind '
          'and then provides the user with the answer.')
TASK = ('Using the numbers {numbers}, create an equation that equals {target}. You can use basic arithmetic '
        'operations (+, -, *, /) and each number can only be used once.')
AUTHOR = (TASK + ' Show your work in <think> </think> tags. And return the final answer in <answer> '
          '</answer> tags, for example <answer> (1 + 2) / 3 </answer>.')
SOURCES = dict(A='rg', B='rg', C='author', D='author', **{f'P{i}': 'author' for i in range(4)})
INTERFACES = dict(A='bare', B='tags', C='bare', D='tags', P0='bare', P1='tags', P2='suffix', P3='tags')
ERRORS = dict(answer_format='format', invalid_token='format', missing_answer='format',
              missing_think='format', division_by_zero='expression', syntax='expression',
              number_multiset='numbers', value='math', correct='correct')
SEED = 2026121102


def templates(cell):
    if cell in ('A', 'C'):
        return [dict(role='user', content=PROMPT)]
    if cell in ('B', 'D'):
        system, user = SYSTEM, AUTHOR
    else:
        system = 'You are a helpful assistant.'
        thinking = ('Show your work in <think> </think> tags.' if cell in ('P2', 'P3')
                    else 'Do not show your work.')
        answer = ('Return the final arithmetic expression in <answer> </answer> tags.'
                  if cell in ('P1', 'P3') else 'Return the final arithmetic expression alone without tags.')
        user = ' '.join([TASK, thinking, answer])
    return [dict(role='system', content=system), dict(role='user', content=user)]


def messages(cell, row):
    numbers = row['numbers']
    if cell in ('A', 'C'):
        numbers = ', '.join(map(str, numbers))
    result = templates(cell)
    result[-1]['content'] = result[-1]['content'].format(numbers=numbers, target=row['target'])
    return result


def grade(text, row, invalid=False):
    mode = row['interface']
    if invalid:
        return 0, 'format', 'invalid_token'
    if mode == 'tags':
        answers = re.findall(r'<answer>(.*?)</answer>', text, flags=re.S)
        if not answers:
            return 0, 'format', 'missing_answer'
        text = answers[-1]
    elif mode == 'suffix':
        match = re.fullmatch(r'\s*<think>.*?</think>(.*)', text, flags=re.S)
        if not match:
            return 0, 'format', 'missing_think'
        text = match[1]
    elif mode != 'bare':
        raise ValueError(mode)
    signed, detail = score(text, row['numbers'], row['target'])
    return int(signed == 1), ERRORS[detail], detail


def advantages(rewards):
    if len(rewards) != 8 or any(type(r) is not int or r not in (0, 1) for r in rewards):
        raise ValueError('Incomplete or invalid binary group')
    signed = [2 * r - 1 for r in rewards]
    return [v - sum(signed) / 8 for v in signed]


def draw_seed(stage, sid, offset=0):
    return int(digest(encode([SEED, stage, sid, offset]))[:16], 16) & ((1 << 63) - 1)


def decode(tokenizer, valid, tokens, row):
    if not 1 <= len(tokens) <= 1024 or any(type(t) is not int or not 0 <= t < 151936 for t in tokens):
        raise ValueError('Invalid trajectory')
    eos = tokenizer.eos_token_id
    stopped = tokens[-1] == eos
    if eos in tokens[:-1] or (not stopped and len(tokens) != 1024):
        raise ValueError('EOS/truncation mismatch')
    invalid = any(t not in valid for t in tokens)
    text = tokenizer.decode(tokens[:-1] if stopped else tokens, skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
    reward, reason, detail = grade(text, row, invalid)
    return dict(tokens=tokens, token_sha256=digest(encode(tokens)), text=text, truncated=not stopped,
                invalid_token=invalid, reward=reward, reason=reason, detail=detail)
