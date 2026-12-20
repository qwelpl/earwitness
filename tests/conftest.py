def pytest_configure(config):
    config.addinivalue_line("markers", "models: needs the ONNX models in ./models (deselect with -m 'not models')")
