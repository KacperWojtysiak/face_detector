# YuNet Face Detection on Rockchip RV1126B

## 1. Project Overview

The objective is to deploy the YuNet face detection model on the Rockchip RV1126B NPU and evaluate the impact of INT8 quantization algorithms, calibration dataset size and input resolution on inference performance and detection accuracy.

The project covers:

- ONNX model inspection and validation.
- WIDER FACE calibration dataset preparation.
- ONNX-to-RKNN INT8 conversion.
- Hardware inference validation on RV1126B.
- Quantization performance comparison.

## 2. Model and Hardware Configuration

### Original ONNX Model

|Parameter|Value|
|---|---|
|Model|`face_detection_yunet_2023mar.onnx`|
|ONNX IR version|6|
|Opset|11|
|Input shape|`[1, 3, 640, 640]`|
|Input layout|NCHW|
|Input type|FLOAT32|
|Output tensors|12|
|Computational graph operators|106|

The model provides three detection scales (strides 8, 16 and 32), with four output groups:

- `cls` – classification scores.
- `obj` – objectness scores.
- `bbox` – bounding box predictions.
- `kps` – five facial landmarks.

### Target Platform

|Parameter|Value|
|---|---|
|SoC|Rockchip RV1126B|
|CPU|4× ARM Cortex-A53|
|Architecture|AArch64|
|OS|Debian GNU/Linux 13|
|Kernel|Linux 6.1.141|
|NPU driver|0.9.8|
|RKNN Runtime|2.3.2|
|RKNN Toolkit2|2.3.2|

## 3. Preprocessing and Calibration

### YuNet Input Configuration

|Parameter|Value|
|---|---|
|Resolution|640 × 640|
|Color format|BGR|
|Layout|NCHW (ONNX) / NHWC (RKNN)|
|Data type|FLOAT32 (ONNX) / INT8 (RKNN)|
|Pixel range|0–255|
|Mean|`[0, 0, 0]`|
|Scale factor|`1.0`|
|Channel swapping|Disabled|

YuNet uses black padding on the bottom and right sides when required to satisfy its input dimension constraints.

### Calibration Dataset

The calibration dataset is generated from the WIDER FACE training set.

|Parameter|Value|
|---|---|
|Source|WIDER FACE Training|
|Annotation file|`wider_face_train_bbx_gt.txt`|
|Image directory|`dataset/WIDER_train/images/`|
|Random seed|42|
|Supported dataset sizes|100, 300, 500, 1000|
|Default resolution|640 × 640|
|Image format|PNG|
|Calibration lists|`calibration_N.txt`|

The preparation script selects images using a fixed random seed, validates the files, applies letterbox resizing and generates calibration lists containing absolute image paths.

Smaller datasets are subsets of larger datasets, ensuring consistent image selection between experiments.

**Calibration and inference preprocessing must be consistent.** The exact padding and resizing procedure should be verified before final accuracy evaluation.

## 4. ONNX-to-RKNN Conversion

The `convert_to_rknn.py` script provides a configurable CLI for generating RKNN models.

### Conversion Configuration

|Parameter|Configuration|
|---|---|
|Target platform|RV1126B|
|Quantization|INT8 (W8A8)|
|Algorithms|Normal, MMSE, KL divergence|
|Methods|Channel, Layer|
|Optimization level|3|
|Default input resolution|640 × 640|

The script loads the ONNX model, configures RKNN Toolkit2, performs quantization, exports the RKNN model and saves experiment metadata in JSON format.

**Important:** The `--input-size` argument does not modify the ONNX graph. A genuine resolution change requires adapting the ONNX input shape and validating the resulting output tensors.

## 5. Hardware Inference Validation

The original INT8 model was successfully loaded and executed on the physical RV1126B NPU.

|Parameter|Result|
|---|---|
|Model|`face_detection_yunet_2023mar.rknn`|
|Model size|Approximately 514 KB|
|Input shape|`[1, 640, 640, 3]`|
|Input layout|NHWC|
|Input type|INT8|
|Output tensors|12|
|Inference status|Successful|

All 12 output tensors were recognized by the RKNN Runtime.

### Initial 100-Iteration Benchmark

A separate benchmark was performed using a 1024 × 768 image resized to 640 × 640.

|Metric|Result|
|---|---|
|Successful iterations|100/100|
|Mean latency|**9.381 ms**|
|Median latency|9.390 ms|
|P95 latency|9.520 ms|
|Minimum latency|9.150 ms|
|Maximum latency|9.750 ms|
|Standard deviation|0.110 ms|
|Calculated throughput|**106.59 FPS**|

The measurements indicate stable inference execution. However, no separate warm-up phase was performed, and the timing scope does not include the complete face detection pipeline.

## 6. Quantization Experiments

Five model variants were compared on the same test image:

`0_Parade_marchingband_1_849.jpg` (1024 × 1385)

All models used a 640 × 640 input and exposed the same 12 output tensors.

### Model Configurations

|Model|Algorithm|Method|Calibration images|
|---|---|---|---|
|Baseline|Original INT8 configuration|—|—|
|`yunet_512_normal.rknn`|Normal|Channel|100|
|`yunet_mmse_100.rknn`|MMSE|Channel|100|
|`yunet_kl_500.rknn`|KL divergence|Channel|500|
|`yunet_mmse_layer_100.rknn`|MMSE|Layer|100|

### Inference Performance

|Model|Latency|Reported FPS|Difference vs. baseline|
|---|---|---|---|
|Baseline|10.33 ms|96.81|—|
|Normal (Channel)|9.76 ms|102.51|+5.5%|
|MMSE (Channel)|9.73 ms|102.82|+5.8%|
|KL divergence (Channel)|10.39 ms|96.29|-0.6%|
|MMSE (Layer)|**9.61 ms**|**104.08**|**+7.0%**|

Lower latency is better.

MMSE Layer achieved the best single-run result, followed by MMSE Channel and Normal Channel. KL divergence did not improve latency compared with the baseline.

**These are single-run measurements.** They do not establish statistically significant performance differences or full application throughput.

### Input Quantization Parameters

|Model|Zero point|Scale|
|---|---|---|
|Baseline|-128|1.000000|
|Normal|-128|1.000000|
|MMSE (Channel)|-128|1.020408|

Parameters for KL and MMSE Layer require separate verification.

### Output Structure and Quantization

All variants expose the same output groups:

|Output group|Stride|Candidates|
|---|---|---|
|Classification (`cls`)|8|6400|
|Classification (`cls`)|16|1600|
|Classification (`cls`)|32|400|
|Objectness (`obj`)|8 / 16 / 32|6400 / 1600 / 400|
|Bounding boxes (`bbox`)|8 / 16 / 32|6400 / 1600 / 400|
|Keypoints (`kps`)|8 / 16 / 32|6400 / 1600 / 400|

Output quantization parameters differ between models. Each tensor must be dequantized using its own scale and zero point:

$$
x_{\mathrm{real}} = (x_{\mathrm{int8}} - ZP) \cdot S  
$$

Raw INT8 values must not be compared directly.

The `rknn_common_test` top-five values are tensor summaries, not final face detection confidence scores. They cannot establish detection accuracy.

## 7. Conclusions

- The YuNet model was successfully converted to RKNN INT8 and executed on the RV1126B NPU.
- All tested variants retain the same 640 × 640 input dimensions and output tensor structure.
- MMSE Layer achieved the lowest single-run latency: **9.61 ms (104.08 FPS)**.
- Normal and MMSE Channel also improved measured latency relative to the baseline.
- KL divergence did not provide a performance improvement in this comparison.
- Model-specific quantization parameters must be applied during output decoding.
- Detection accuracy has not yet been established.
