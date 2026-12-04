# Isolated containment suppression changes

This directory is an isolated copy for the current conversation. The original `yolo-master` source files were not edited.

The implementation is mirrored under `Ultralytics/` and `pkg/ultralytics/`. Regression tests are under `tests/`.

Changed files:

- `Ultralytics/utils/nms.py`
- `Ultralytics/engine/predictor.py`
- `Ultralytics/cfg/default.yaml`
- `tests/test_iomin_suppression.py`
- `tests/test_sparse_sahi_containment.py`

The containment pass remains opt-in through `use_iomin_suppress`. It preserves the larger box and its raw score. Sparse SAHI uses the same pass after global and slice detections are merged.
