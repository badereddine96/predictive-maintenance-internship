.PHONY: help train clean test

help:
	@echo "Predictive Maintenance Project - Makefile"
	@echo ""
	@echo "Available targets:"
	@echo "  train       - Train the predictive maintenance model"
	@echo "  clean       - Remove generated artifacts"
	@echo "  test        - Run tests (if available)"
	@echo "  help        - Show this help message"

train:
	python scripts/train_model.py

clean:
	rm -f models/best_model.joblib
	rm -f reports/model_metrics.json
	rm -f reports/model_evaluation.png
	@echo "Cleaned model artifacts"

test:
	@echo "No tests configured yet"
	@echo "Add pytest or unittest commands here"
