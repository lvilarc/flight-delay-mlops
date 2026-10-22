"""Project locations shared by the training code.

Kept in its own small module so it stays when the temporary data loading (dataset.py) is replaced.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
