# Changelog

## 0.1.1 - 2026-12-01

- Tests: the `--cool-to` end-to-end test failed on a busy machine. Its fake GPU cooled after a
  fixed 2 seconds, sometimes before the simulated server had started. It now stays hot until the
  sweep reports that it is waiting.
- No change to how the tool behaves.

## 0.1.0

- First release.
