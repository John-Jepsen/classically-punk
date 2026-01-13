import pandas as pd

from classically_punk.data.cleaning import clean_feature_frame


def test_clean_feature_frame_basic():
    df = pd.DataFrame(
        [
            {"track_id": "1", "path": "a.wav", "label": "rock", "tempo": 120.0, "zcr_mean": 0.1},
            {"track_id": "1", "path": "a.wav", "label": "rock", "tempo": 120.0, "zcr_mean": 0.1},
            {"track_id": "2", "path": "b.wav", "label": "", "tempo": None, "zcr_mean": float("inf")},
        ]
    )

    cleaned, stats = clean_feature_frame(
        df,
        label_col="label",
        path_col="path",
        id_cols=["track_id"],
        drop_missing_label=True,
        fill_strategy="median",
        clip_quantile=0.999,
    )

    assert stats.rows_in == 3
    assert stats.rows_out == 1
    assert stats.dropped_duplicates == 1
    assert stats.dropped_missing_label == 1
    assert cleaned.isna().sum().sum() == 0
    assert cleaned.iloc[0]["track_id"] == "1"
