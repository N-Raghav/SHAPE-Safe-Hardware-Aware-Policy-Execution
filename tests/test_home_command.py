import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("send_home", Path(__file__).parents[1] / "scripts/send_home_command.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class HomeCommandTests(unittest.TestCase):
    def test_home_has_six_zero_radian_targets(self):
        self.assertEqual(module.HOME, {f"_{i}": 0.0 for i in range(1, 7)})


if __name__ == "__main__":
    unittest.main()
