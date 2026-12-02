#!/usr/bin/env python3
"""Check that this interpreter has Python development headers (Python.h).

vLLM compiles small native helpers through Triton while it runs. Package
installation and pip check succeed without the headers, but inference fails.
Exit status: 0 headers found, 3 headers missing, 4 unexpected Python version.
"""
import argparse
from pathlib import Path
import sys
import sysconfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-version', help='Required major.minor version, for example 3.12')
    args = parser.parse_args()
    header = Path(sysconfig.get_path('include')) / 'Python.h'
    print(f'{sys.executable} Python {sys.version.split()[0]}: {header} '
          f'{"found" if header.is_file() else "missing"}', flush=True)
    if args.require_version and '%d.%d' % sys.version_info[:2] != args.require_version:
        print(f'Expected Python {args.require_version}', file=sys.stderr)
        return 4
    return 0 if header.is_file() else 3


if __name__ == '__main__':
    raise SystemExit(main())
