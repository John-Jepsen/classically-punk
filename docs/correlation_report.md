# Correlation Report

Source: `data_samples/gtzan_features.csv`
Rows (usable numeric values per column): ~1000
Numeric columns: 92

## Missingness (numeric columns)
| Feature | Missing values |
| --- | ---: |
| tempo | 0 |
| zcr_mean | 0 |
| centroid_mean | 0 |
| rolloff_mean | 0 |
| rms_mean | 0 |
| rms_std | 0 |
| rms_median | 0 |
| contrast_mean_0 | 0 |
| contrast_mean_1 | 0 |
| contrast_mean_2 | 0 |
| contrast_mean_3 | 0 |
| contrast_mean_4 | 0 |
| contrast_mean_5 | 0 |
| contrast_mean_6 | 0 |
| tonnetz_mean_0 | 0 |
| tonnetz_mean_1 | 0 |
| tonnetz_mean_2 | 0 |
| tonnetz_mean_3 | 0 |
| tonnetz_mean_4 | 0 |
| tonnetz_mean_5 | 0 |
| chroma_mean_0 | 0 |
| chroma_mean_1 | 0 |
| chroma_mean_2 | 0 |
| chroma_mean_3 | 0 |
| chroma_mean_4 | 0 |
| chroma_mean_5 | 0 |
| chroma_mean_6 | 0 |
| chroma_mean_7 | 0 |
| chroma_mean_8 | 0 |
| chroma_mean_9 | 0 |
| chroma_mean_10 | 0 |
| chroma_mean_11 | 0 |
| mfcc_mean_0 | 0 |
| mfcc_mean_1 | 0 |
| mfcc_mean_2 | 0 |
| mfcc_mean_3 | 0 |
| mfcc_mean_4 | 0 |
| mfcc_mean_5 | 0 |
| mfcc_mean_6 | 0 |
| mfcc_mean_7 | 0 |
| mfcc_mean_8 | 0 |
| mfcc_mean_9 | 0 |
| mfcc_mean_10 | 0 |
| mfcc_mean_11 | 0 |
| mfcc_mean_12 | 0 |
| mfcc_mean_13 | 0 |
| mfcc_mean_14 | 0 |
| mfcc_mean_15 | 0 |
| mfcc_mean_16 | 0 |
| mfcc_mean_17 | 0 |
| mfcc_mean_18 | 0 |
| mfcc_mean_19 | 0 |
| mfcc_delta_mean_0 | 0 |
| mfcc_delta_mean_1 | 0 |
| mfcc_delta_mean_2 | 0 |
| mfcc_delta_mean_3 | 0 |
| mfcc_delta_mean_4 | 0 |
| mfcc_delta_mean_5 | 0 |
| mfcc_delta_mean_6 | 0 |
| mfcc_delta_mean_7 | 0 |
| mfcc_delta_mean_8 | 0 |
| mfcc_delta_mean_9 | 0 |
| mfcc_delta_mean_10 | 0 |
| mfcc_delta_mean_11 | 0 |
| mfcc_delta_mean_12 | 0 |
| mfcc_delta_mean_13 | 0 |
| mfcc_delta_mean_14 | 0 |
| mfcc_delta_mean_15 | 0 |
| mfcc_delta_mean_16 | 0 |
| mfcc_delta_mean_17 | 0 |
| mfcc_delta_mean_18 | 0 |
| mfcc_delta_mean_19 | 0 |
| mfcc_delta2_mean_0 | 0 |
| mfcc_delta2_mean_1 | 0 |
| mfcc_delta2_mean_2 | 0 |
| mfcc_delta2_mean_3 | 0 |
| mfcc_delta2_mean_4 | 0 |
| mfcc_delta2_mean_5 | 0 |
| mfcc_delta2_mean_6 | 0 |
| mfcc_delta2_mean_7 | 0 |
| mfcc_delta2_mean_8 | 0 |
| mfcc_delta2_mean_9 | 0 |
| mfcc_delta2_mean_10 | 0 |
| mfcc_delta2_mean_11 | 0 |
| mfcc_delta2_mean_12 | 0 |
| mfcc_delta2_mean_13 | 0 |
| mfcc_delta2_mean_14 | 0 |
| mfcc_delta2_mean_15 | 0 |
| mfcc_delta2_mean_16 | 0 |
| mfcc_delta2_mean_17 | 0 |
| mfcc_delta2_mean_18 | 0 |
| mfcc_delta2_mean_19 | 0 |

## Top positive correlations (Pearson)
| Feature A | Feature B | r |
| --- | --- | --- |
| rms_mean | rms_median | 0.9892 |
| centroid_mean | rolloff_mean | 0.9798 |
| contrast_mean_3 | contrast_mean_4 | 0.9234 |
| contrast_mean_2 | contrast_mean_3 | 0.8921 |
| zcr_mean | centroid_mean | 0.8746 |
| contrast_mean_1 | contrast_mean_2 | 0.8599 |
| mfcc_mean_5 | mfcc_mean_7 | 0.8392 |
| contrast_mean_2 | contrast_mean_4 | 0.8221 |
| mfcc_mean_7 | mfcc_mean_9 | 0.8125 |
| contrast_mean_4 | contrast_mean_5 | 0.8102 |
| mfcc_mean_9 | mfcc_mean_11 | 0.8090 |
| rms_mean | mfcc_mean_0 | 0.8081 |
| rms_median | mfcc_mean_0 | 0.8080 |
| mfcc_mean_6 | mfcc_mean_8 | 0.7882 |
| zcr_mean | rolloff_mean | 0.7800 |

## Top negative correlations (Pearson)
| Feature A | Feature B | r |
| --- | --- | --- |
| centroid_mean | mfcc_mean_1 | -0.9403 |
| rolloff_mean | mfcc_mean_1 | -0.9348 |
| contrast_mean_6 | mfcc_mean_6 | -0.7842 |
| zcr_mean | mfcc_mean_1 | -0.7592 |
| contrast_mean_6 | mfcc_mean_8 | -0.7531 |
| contrast_mean_6 | mfcc_mean_10 | -0.6969 |
| contrast_mean_6 | mfcc_mean_4 | -0.6951 |
| contrast_mean_6 | mfcc_mean_12 | -0.6938 |
| contrast_mean_2 | mfcc_mean_0 | -0.6877 |
| contrast_mean_3 | chroma_mean_3 | -0.6804 |
| contrast_mean_3 | mfcc_mean_0 | -0.6790 |
| contrast_mean_3 | chroma_mean_1 | -0.6716 |
| contrast_mean_2 | chroma_mean_6 | -0.6693 |
| contrast_mean_3 | chroma_mean_6 | -0.6676 |
| contrast_mean_3 | chroma_mean_8 | -0.6665 |

## Notes
- Correlations are computed after excluding label/path columns.
- For stable results, run this on a cleaned feature set with 100+ rows.