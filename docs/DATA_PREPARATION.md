# Data Preparation

SPeCTrA-Sum does not ship datasets. Prepare CSV files and raw-image LMDB stores, then update paths in `configs/image_text_config.json` under `data`.

## CSV format (anchored, recommended)

Each split (train / validation / test) is a CSV with:

| Column | Description |
|--------|-------------|
| `Anchored_Body` | Article text with `<IMG1>`, `<IMG2>`, … tags where images belong |
| `Ordered_Images` | JSON array of image paths, in anchor order |
| `Summary` | Target summary |

Example:

```csv
id,Anchored_Body,Ordered_Images,Summary
1,"The match shows <IMG1> a goal and <IMG2> the celebration.","[""goal.jpg"", ""celebration.jpg""]","Team wins after late goal."
```

**Legacy format** (still supported): `Body`, `Image_Paths`, `Summary` — images are treated as if placed at the start of the text.

Set `data.max_images` in the config to cap images per example (default: 5).

## Raw image LMDBs

Training and inference load JPEG/PNG bytes from LMDB files configured under `data`:

- `raw_images_lmdb_path` — train split
- `raw_images_validation_lmdb_path` — validation split
- `raw_images_test_lmdb_path` — test split

Each LMDB key should map to the image path referenced in your CSV `Ordered_Images` arrays.

## Directory layout (example)

```
data/
  anchored_train_dataset.csv
  anchored_validation_dataset.csv
  anchored_test_dataset.csv
  Images_LMDBs/
    train_images.lmdb
    validation_images.lmdb
    test_images.lmdb
```

## Config keys to update

```json
"data": {
  "data_path": "data/anchored_train_dataset.csv",
  "validation_path": "data/anchored_validation_dataset.csv",
  "test_path": "data/anchored_test_dataset.csv",
  "raw_images_lmdb_path": "data/Images_LMDBs/train_images.lmdb",
  "raw_images_validation_lmdb_path": "data/Images_LMDBs/validation_images.lmdb",
  "raw_images_test_lmdb_path": "data/Images_LMDBs/test_images.lmdb"
}
```
