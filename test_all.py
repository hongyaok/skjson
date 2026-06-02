import sys
import pytest

if __name__ == "__main__":
    # Runs all tests in the 'tests' directory
    # -v: verbose mode, shows the name of each test as it runs
    # -s: disables stdout capturing, allowing print() statements to show in the terminal immediately
    print("Running all skjson tests...")
    exit_code = pytest.main(["tests", "-v", "-s"])
    sys.exit(exit_code)
