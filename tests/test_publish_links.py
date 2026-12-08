"""Hugging Face cards must not contain repository-relative links, which the Hub resolves against the repo root."""

from study.design import GITHUB
from study.publish import absolute_links


def test_relative_links_point_at_github_and_others_stay():
    text = "[code](src/study/training.py) [web](https://x.org/a) [here](#results) [m](mailto:a@b.c)"
    assert absolute_links(text) == (f"[code]({GITHUB}/blob/main/src/study/training.py) [web](https://x.org/a) "
                                    "[here](#results) [m](mailto:a@b.c)")
    assert absolute_links("[p](learnability.md)", "reports/") == f"[p]({GITHUB}/blob/main/reports/learnability.md)"
