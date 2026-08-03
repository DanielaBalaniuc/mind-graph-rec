"""
check_overlap.py

Quantifies how much the MINDsmall train and dev splits actually share users
and articles. Run this once to get real numbers instead of guessing --
useful context for interpreting evaluate.py's results and for writing an
honest line about it in a README or resume bullet.

Usage:
    python3 check_overlap.py --train_dir data/MINDsmall_train/MINDsmall_train --dev_dir data/MINDsmall_dev/MINDsmall_dev
"""

import argparse

from build_graph import load_behaviors, load_news


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--dev_dir", required=True)
    args = parser.parse_args()

    train_behaviors = load_behaviors(args.train_dir)
    dev_behaviors = load_behaviors(args.dev_dir)
    train_news = load_news(args.train_dir)
    dev_news = load_news(args.dev_dir)

    train_users = set(train_behaviors["user_id"].unique())
    dev_users = set(dev_behaviors["user_id"].unique())
    train_articles = set(train_news["news_id"].unique())
    dev_articles = set(dev_news["news_id"].unique())

    shared_users = train_users & dev_users
    shared_articles = train_articles & dev_articles

    print(f"Train users:  {len(train_users):>7}")
    print(f"Dev users:    {len(dev_users):>7}")
    print(f"Shared users: {len(shared_users):>7}  "
          f"({100 * len(shared_users) / len(dev_users):.1f}% of dev users also in train)")
    print()
    print(f"Train articles:  {len(train_articles):>7}")
    print(f"Dev articles:    {len(dev_articles):>7}")
    print(f"Shared articles: {len(shared_articles):>7}  "
          f"({100 * len(shared_articles) / len(dev_articles):.1f}% of dev articles also in train)")


if __name__ == "__main__":
    main()
