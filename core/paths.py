"""Folders of the repository. Scripts write their inputs and outputs under data/ and figure/."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_dir(*parts):
    """<repository>/data/<parts...>, created if missing."""
    d = os.path.join(ROOT, 'data', *parts)
    os.makedirs(d, exist_ok=True)
    return d


def fig_dir():
    """<repository>/figure, created if missing."""
    d = os.path.join(ROOT, 'figure')
    os.makedirs(d, exist_ok=True)
    return d
