PYTHON ?= python3
PORT ?= 8731

.PHONY: setup run test eval

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) get_models.py

run:
	$(PYTHON) -m uvicorn earwitness.server:app --port $(PORT)

test:
	$(PYTHON) -m pytest -q

eval:
	@echo "Synthetic clips (macOS, needs say and ffmpeg):"
	@echo "  $(PYTHON) eval/make_clips.py && $(PYTHON) eval/whisper_runs.py tiny.en base.en small.en && $(PYTHON) eval/score.py"
	@echo "Held-out voices and the ablation:"
	@echo "  $(PYTHON) eval/make_clips.py --heldout && EW_CLIPS=eval/heldout $(PYTHON) eval/ablation.py"
	@echo "Real speech (download LibriSpeech dev-clean-2 first):"
	@echo "  $(PYTHON) eval/pauses.py ~/Downloads/LibriSpeech/dev-clean-2"
	@echo "  $(PYTHON) eval/librispeech.py ~/Downloads/LibriSpeech/dev-clean-2"
	@echo "  $(PYTHON) eval/ablation_libri.py ~/Downloads/LibriSpeech/dev-clean-2"
	@echo "  $(PYTHON) eval/terms.py   # reads LibriSpeech from ~/Downloads"
