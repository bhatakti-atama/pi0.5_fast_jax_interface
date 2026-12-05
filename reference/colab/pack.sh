#!/usr/bin/env bash
# Package this project's committed files for upload to Google Drive (no git remote needed).
# Run locally from the project root:  bash reference/colab/pack.sh
# Output: pi05-engine.tar.gz  (upload it to MyDrive/pi05_engine/ in Google Drive)
set -euo pipefail
git archive --format=tar.gz -o pi05-engine.tar.gz HEAD
echo "wrote $(pwd)/pi05-engine.tar.gz ($(du -h pi05-engine.tar.gz | cut -f1)) from commit $(git rev-parse --short HEAD)"
