"""Run from the repository root: python -m scripts.preprocess_weather."""
import argparse
import json
from src.environment.weather import preprocess, RAW, ROOT

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', default=RAW)
    parser.add_argument('--output', default=ROOT / 'data/processed')
    args = parser.parse_args()
    print(json.dumps(preprocess(args.raw, args.output), indent=2))
