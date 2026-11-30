def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long tests on the largest datasets (skip with -m 'not slow')")
