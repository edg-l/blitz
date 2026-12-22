"""The command line of the generators: `gen_<shape>.py --seed N --out FILE`."""
import argparse


def main(gen):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.out, "w") as f:
        f.write(gen(args.seed).program())
