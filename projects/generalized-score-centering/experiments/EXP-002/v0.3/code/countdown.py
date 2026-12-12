"""Exact Countdown verification and independent subset dynamic programming."""
import ast
from collections import Counter
from fractions import Fraction
from functools import cache
import operator
import re


PROMPT = ('Use each of the numbers {numbers} exactly once to make {target}. '
          'Use only +, -, *, / and parentheses. Return only the arithmetic expression. '
          'Do not include an equals sign, the target result, explanations, Markdown or XML tags.')
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def score(text, numbers, target, *, invalid_token=False):
    if invalid_token:
        return -1, 'invalid_token'
    text = text.strip()
    if not text or not re.fullmatch(r'[0-9+*/() \t\r\n-]+', text):
        return -1, 'answer_format'
    used = Counter()

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used[node.value] += 1
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            return UNARY[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            return BINARY[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError('Unsupported AST node')

    try:
        value = evaluate(ast.parse(text, mode='eval').body)
    except ZeroDivisionError:
        return -1, 'division_by_zero'
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return -1, 'syntax'
    if used != Counter(numbers):
        return -1, 'number_multiset'
    if value != target:
        return -1, 'value'
    return 1, 'correct'


@cache
def partitions(mask):
    pairs = []
    left = (mask - 1) & mask
    while left:
        right = mask ^ left
        if (left.bit_count(), left) < (right.bit_count(), right):
            pairs.append((left, right))
        left = (left - 1) & mask
    return sorted(pairs, key=lambda p: (p[0].bit_count(), p[0]))


def witness(numbers, target):
    """Enumerate small halves and solve the other halves by exact inverse operations."""
    @cache
    def values(mask):
        if mask.bit_count() == 1:
            n = numbers[mask.bit_length() - 1]
            return {Fraction(n): str(n), Fraction(-n): f'(-{n})'}
        result = {}
        for left, right in partitions(mask):
            for x, a in values(left).items():
                for y, b in values(right).items():
                    result.setdefault(x + y, f'({a}+{b})')
                    result.setdefault(x - y, f'({a}-{b})')
                    result.setdefault(y - x, f'({b}-{a})')
                    result.setdefault(x * y, f'({a}*{b})')
                    if y:
                        result.setdefault(x / y, f'({a}/{b})')
                    if x:
                        result.setdefault(y / x, f'({b}/{a})')
        return result

    @cache
    def solve(mask, goal):
        if mask.bit_count() <= 3:
            return values(mask).get(goal)
        for left, right in partitions(mask):
            for x, a in values(left).items():
                if not x and not goal:
                    # A product with a zero factor accepts any valid remaining sum.
                    other = '+'.join(str(n) for i, n in enumerate(numbers) if right & (1 << i))
                    return f'({a}*({other}))'
                choices = [(goal-x, '+', False), (x-goal, '-', False), (goal+x, '-', True)]
                if x:
                    choices.extend([(goal/x, '*', False), (goal*x, '/', True)])
                    if goal:
                        choices.append((x/goal, '/', False))
                for needed, op, reverse in choices:
                    b = solve(right, needed)
                    if b is not None:
                        return f'({b}{op}{a})' if reverse else f'({a}{op}{b})'
        return None

    answer = solve((1 << len(numbers)) - 1, Fraction(target))
    solve.cache_clear()
    values.cache_clear()
    return answer
