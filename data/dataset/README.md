# Dataset Guide

## Objective
Build a balanced dataset for rank detection without bias from repeated scene/session conditions.

## Manifest format (JSONL)
Each line:
- image: absolute/relative path
- cards: comma-separated rank sequence (e.g. "4,5" or "3,J")
- session_id: capture session grouping key
- device_id: capture device key
- optional: lighting, background, deck_id, blur_level

## Split policy
- Split by `session_id` and `device_id` (group split), not random image split.
- Maintain disjoint train/val/test sessions.
- Keep a hard test subset from unseen deck/background/device.

## Labeling policy
- Primary label: rank sequence by left-to-right order.
- Phase 2+: add bbox labels for card and top-left index ROI.
