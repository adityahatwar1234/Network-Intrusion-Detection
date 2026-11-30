"""
Single entry point. Run this file and it does everything:
  1. Generates a synthetic NSL-KDD-format dataset if data/ is empty
     (skips this step automatically if you've dropped in the real
     KDDTrain+.txt / KDDTest+.txt files instead -- see README.md)
  2. Preprocesses the data
  3. Trains Decision Tree, Random Forest, K-Means, and the autoencoder
  4. Evaluates all four, including the zero-day detection comparison
  5. Saves a report + confusion matrix plots to results/

Usage:
    python run_project.py
"""
import os
import sys

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC_DIR)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def ensure_data():
    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path = os.path.join(DATA_DIR, "KDDTest+.txt")
    if os.path.exists(train_path) and os.path.exists(test_path):
        print(f"Found existing dataset in {DATA_DIR} -- using that.\n")
        return
    print("No dataset found in data/ -- generating a synthetic NSL-KDD-format")
    print("dataset so the project runs with zero setup. To use the REAL NSL-KDD")
    print("dataset instead, see README.md for the download link, drop the two")
    print("files into data/, and re-run this script.\n")
    import generate_synthetic_data
    generate_synthetic_data.main()
    print()


def main():
    ensure_data()

    import evaluate
    evaluate.main()


if __name__ == "__main__":
    main()
