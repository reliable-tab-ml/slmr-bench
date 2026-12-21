# Contributing

Contributions are welcome through GitHub issues and pull requests.

Before submitting a change:

1. keep raw datasets, checkpoints, credentials, and generated `runs/` files
   outside the repository;
2. add or update tests for any changed registry or execution contract;
3. run `python -m unittest discover -s tests -v`;
4. run `slmr-bench check-release`;
5. document any numerical portability implication.

Dataset and model extensions must follow `docs/EXTENDING.md`. Changes that
alter a published estimand, aggregation rule, or reported value should be
clearly identified and must not be presented as reproduction of the submitted
paper.

