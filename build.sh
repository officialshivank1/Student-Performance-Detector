#!/usr/bin/env bash
# Exit on error
set -o errexit

pip install -r requirements.txt

# Train the model once during build
python train_model.py
