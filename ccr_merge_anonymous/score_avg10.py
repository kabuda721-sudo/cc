#!/usr/bin/env python3
"""Aggregate ten native evaluation scores, given in percentage points."""

import argparse
import math

TASKS = (
    'VizWiz', 'GQA', 'MathVista', 'MathVision', 'ChartQA', 'TextVQA', 'OCRVQA',
    'RefCOCO', 'RefCOCO+', 'RefCOCOg',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Provide the native task score for each benchmark. MathVista and MathVision '
        'use the category macros produced by their corresponding scoring code. '
        'RefCOCO scores use accuracy at IoU 0.5.'
    ))
    parser.add_argument('scores', nargs='+', metavar='TASK=SCORE')
    args = parser.parse_args()
    scores = {}
    for entry in args.scores:
        task, separator, value = entry.partition('=')
        if not separator or task not in TASKS or task in scores:
            parser.error(f'invalid or repeated task score: {entry}')
        try:
            score = float(value)
        except ValueError:
            parser.error(f'invalid score for {task}: {value}')
        if not math.isfinite(score) or not 0 <= score <= 100:
            parser.error(f'{task} score must be a finite percentage between 0 and 100')
        scores[task] = score
    missing = [task for task in TASKS if task not in scores]
    if missing:
        parser.error('missing scores for ' + ', '.join(missing))
    print(f'Avg10 {math.fsum(scores.values()) / len(TASKS):.10f}')


if __name__ == '__main__':
    main()
