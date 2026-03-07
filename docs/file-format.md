# The .tnsr file format, version 1

A `.tnsr` file holds named tensors and JSON metadata. Models, checkpoints and plain sets of tensors all use it.

| Position | Size | Content |
|---|---|---|
| 0 | 4 bytes | The letters `TNSR` |
| 4 | 4 bytes | Format version, unsigned |
| 8 | 8 bytes | Length of the header, unsigned |
| 16 | as given | Header: UTF-8 JSON, padded with spaces |
| after the header | to the end | Data |

All numbers are little-endian. The padding places the data at a multiple of 64 bytes.

## Header

```json
{
  "metadata": {"kind": "checkpoint"},
  "tensors": [
    {"name": "model/0.weight", "dtype": "float32", "shape": [32, 2], "offset": 0}
  ],
  "bytes": 256,
  "checksum": 1234567890
}
```

- `offset` counts bytes from the start of the data and is a multiple of 64.
- `dtype` is `float32`, `float64`, `int64` or `bool`. A bool takes one byte, 0 or 1.
- Elements are stored in row-major order.
- `bytes` is the size of the data. `checksum` is its CRC-32.

## Rules for readers

A reader rejects the file if the version is unknown, the data size is wrong, two tensors share a name, tensors overlap or leave the data, or the checksum differs. The checksum finds accidental damage. It does not protect against deliberate changes.

Reading a file never runs code from it, unlike `pickle`.

## Checkpoints

`Trainer` stores a checkpoint as follows.

| Name | Content |
|---|---|
| `model/<path>` | Current parameters and buffers |
| `best/<path>` | Parameters with the lowest validation loss so far |
| `optimizer/<slot>/<index>` | Running averages of the optimizer |
| metadata `training` | Epoch, step, history, optimizer and scheduler settings, generator states |
