"""Downloads the two ONNX models (about 92 MB) into ./models."""
from earwitness.models import fetch

fetch(verbose=True)
