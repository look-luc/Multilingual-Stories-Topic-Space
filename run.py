import argparse

from src.multilingual_stories_topic_space.main import main

parser = argparse.ArgumentParser(
    description="Run topic space, visualization, or full pass workflows"
)
if __name__ == "__main__":
    parser.add_argument(
        "--lda", action="store_true", default=False, help="LDA trainer"
    )
    parser.add_argument(
        "--parse_out",
        action="store_true",
        default=False,
        help="Parsing output from LDA run",
    )
    parser.add_argument(
        "--full_pass",
        action="store_true",
        default=False,
        help="Runs the full visualization and similarity pass",
    )
    args = parser.parse_args()
    main(args.lda, args.parse_out, args.full_pass)
    print("finished")
