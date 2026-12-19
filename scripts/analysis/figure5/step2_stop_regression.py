"""按相同的事件和重采样规则估计图 5a、b、d 的停止曲线。"""

from argparse import ArgumentParser

from .regression import write_tables

STEMS = {"a": "a_stop_by_reward", "b": "b_stop_by_expected_reward", "d": "d_policy_uncertainty"}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--panels", nargs="+", choices=STEMS, default=list(STEMS))
    args = parser.parse_args()
    write_tables(args.panels, [STEMS[p] for p in args.panels], workers=args.workers)


if __name__ == "__main__":
    main()
