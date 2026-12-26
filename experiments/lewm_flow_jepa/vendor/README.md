# Pinned upstream model code

The four Python files in `lewm/` and `flow_jepa/` are copied from these MIT-licensed upstream revisions:

- `lucas-maes/le-wm` at `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`
- `HuoYanchen/Flow-JEPA` at `6b6a88b45a93ba1bcb2ce65af6c2003e771fe376`

The copied `jepa.py` and `module.py` files retain upstream prediction and loss code. Their upstream licenses are included beside them. Training constructors and the shared scratch pixel encoder live in `train_model.py`; no upstream source is modified here.
