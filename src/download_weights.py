"""Get the trained weights onto this computer.

From DagsHub:        python src/download_weights.py          (what the demo needs)
                     python src/download_weights.py --all    (also what training and evaluation need)
From the Kaggle zip: python src/download_weights.py --zip "C:/Users/you/Downloads/nlp_artifacts.zip"
"""
import argparse

import tracking

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", help="path of nlp_artifacts.zip, if you downloaded it from Kaggle")
    parser.add_argument("--all", action="store_true", help="also get the files only used for training and evaluation")
    args = parser.parse_args()
    if args.zip:
        tracking.open_zip(args.zip)
    elif not tracking.download(everything=args.all):
        raise SystemExit(1)
