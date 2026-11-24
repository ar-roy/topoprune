- `ph_score` contains precomputed persistence + density scores for a dataset.
- `td_mislabel_data_score` contains precomputed mislabel scores which are generally captured over training.

Both of these can be directly used to run the coreset generation (`main.py`) without needing to run `selection_multipers.py` beforehand.