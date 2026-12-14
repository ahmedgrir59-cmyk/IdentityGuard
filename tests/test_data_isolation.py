import unittest
from pathlib import Path


class DataIsolationTests(unittest.TestCase):
    def test_gitignore_covers_private_data_and_serialized_models(self):
        root = Path(__file__).resolve().parents[1]
        rules = {line.strip() for line in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")}
        self.assertTrue({"data/", "datasets/", "artifacts/", ".venv/", "*.wav", "*.joblib"}.issubset(rules))


if __name__ == "__main__":
    unittest.main()
