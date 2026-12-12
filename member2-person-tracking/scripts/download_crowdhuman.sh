#!/bin/bash
# Resumable download of CrowdHuman from the dataset author's Hugging Face repo (sshao0516/CrowdHuman).
# Test archive is intentionally skipped (no public labels). Re-run to resume.
DEST="/c/Dataset/CrowdHuman/raw"
BASE="https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main"
for f in annotation_train.odgt annotation_val.odgt CrowdHuman_val.zip CrowdHuman_train01.zip CrowdHuman_train02.zip CrowdHuman_train03.zip; do
  echo "[$(date +%T)] START $f"
  curl -L --fail -C - --retry 5 --retry-delay 10 -sS -o "$DEST/$f" "$BASE/$f" && echo "[$(date +%T)] DONE  $f $(stat -c %s "$DEST/$f") bytes" || echo "[$(date +%T)] FAIL  $f"
done
echo "[$(date +%T)] ALL_FINISHED"
