"""Run the original web validator on the native evidence directory."""
import argparse
import json
from pathlib import Path

from app.dataset import validate


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    answer=validate(cli.parse_args().root/'native')
    print(json.dumps(answer,ensure_ascii=False,indent=2))
    if not answer['valid'] or answer['records']!=100:
        raise SystemExit(1)

