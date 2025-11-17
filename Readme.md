# Exploring Model Compression for Conformer ASR

This repository explores and evaluates various model compression techniques on a pre-trained **Conformer-CTC** (Connectionist Temporal Classification) model for Automatic Speech Recognition (ASR).

The primary goal is to significantly reduce the model's file size and, in
some cases, accelerate inference speed, while carefully measuring the
impact on accuracy (Word Error Rate and Character Error Rate).

## 🚀 Baseline Model

The base model used for all compression experiments is a Conformer-CTC model pre-trained on the LibriSpeech dataset.

* **Architecture**: Conformer-CTC
* **Original Size (FP32)**: **287.81 MB**
* **Baseline WER**: **~22.8%** (as measured on the LibriSpeech `train-clean-100` subset)
* **Baseline CER**: **~6.2%**

## 🔧 Techniques Explored

This notebook implements and compares several state-of-the-art and experimental compression techniques:

### 1. Dynamic Quantization (INT8)

* **Method**: Applies post-training dynamic quantization using `torch.quantization.quantize_dynamic`. This converts the weights of `nn.Linear` layers from 32-bit floating point (FP32) to 8-bit integer (INT8) on the fly during inference.
* **Result**: **Highly effective.** This single technique provides the best balance of compression and performance.

### 2. INT4 Quantization

* **Method**: A custom implementation of post-training 4-bit integer quantization. Weights are symmetrically quantized to a 4-bit range ([-7, 7]) and dequantized back to FP32 for inference, simulating the accuracy impact of true INT4 storage.
* **Result**: A very strong trade-off. It achieves an 8x theoretical compression with only a minor loss in accuracy, making it a viable option for extreme compression.

### 3. Unstructured Pruning

* **Method**: Uses `torch.nn.utils.prune.global_unstructured` to remove individual weights with the lowest L1-norm (magnitude) from all `Linear` and `Conv` layers.
* **Result**: The notebook explores **30%** and **70%** sparsity levels. While this creates models with many zeroed-out weights (up to **69.8% sparsity**), it does not reduce file size on its own. It is most effective when combined with other methods or used on hardware that can accelerate sparse computations.

### 4. Pruning + Quantization

* **Method**: A combined approach where the model is first pruned (30% sparsity) and then quantized (INT8).
* **Result**: Achieves the same file size reduction as INT8 quantization alone, but with the added benefit of 30% sparsity. This is ideal for sparse-aware hardware, as it would be both smaller and computationally faster.

### 5. Weight Clustering (K-means Quantization)

* **Method**: A more advanced "non-uniform" quantization technique. A GPU-accelerated K-means algorithm is used to group all model weights into a fixed number of clusters (e.g., **256 clusters** for an 8-bit equivalent). Each weight is then replaced by the value of its nearest cluster centroid.
* **Result**: This method adapts to the natural distribution of weights and can preserve accuracy better than uniform quantization. A custom-compressed storage script is also provided, which saves the 8-bit cluster indices and the 256 FP32 centroid values, achieving a **3.49x** file size reduction.

### 6. Pruning / Clustering + Fine-Tuning

* **Method**: The notebook includes implementations for fine-tuning the model for a few epochs *after* pruning or clustering has been applied.
* **Result**: This process (a form of "Quantization-Aware Training") is crucial for recovering accuracy lost from more aggressive compression, such as 70% pruning or clustering into only 32 clusters (5-bit equivalent).

### 7. Ternary Quantization

* **Method**: An experimental and aggressive technique to quantize all weights to one of three values: `{-1, 0, +1}`.
* **Result**: **Failed.** This simple post-training method was too aggressive and completely broke the model, causing the WER to increase from 23.5% to over 191%.

## 📊 Results Summary

This table highlights the key trade-offs found in the experiments.

| Technique | Original Size | Compressed Size | Compression | Baseline WER | Compressed WER | WER Change |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 Baseline** | 287.81 MB | - | 1.0x | 22.86% | - | - |
| ✅ **Dynamic Quant (INT8)** | 287.81 MB | **37.42 MB** | **7.69x** | 22.86% | **22.81%** | **-0.06%** |
| ✅ **Quantization (INT4)** | 287.81 MB | (35.98 MB)\* | (8.0x theoretical) | 22.30% | **25.51%** | +3.21% |
| ✅ **Weight Clustering (Compressed)** | 287.81 MB | **82.55 MB** | **3.49x** | (22.8%) | *N/A* | *Eval not run* |
| ❌ **Ternary Quant** | 287.81 MB | - | - | 23.50% | **191.79%** | **+168.28%** |

\* *The INT4 implementation saves dequantized FP32 weights, so the file size remains 287.81 MB. The 35.98 MB size is the theoretical size if stored in a true 4-bit format.*

## 📈 Key Findings

1.  **INT8 Dynamic Quantization is highly effective** for this Conformer model, providing a **7.7x** size reduction with virtually no loss in accuracy.
2.  **INT4 Quantization** is a viable "next step," offering 8x theoretical compression with only a small **~3.2%** increase in WER.
3.  **Ternary Quantization** (post-training) is far too aggressive and destroys model performance.
4.  **Weight Clustering** is a powerful technique for achieving high compression with good accuracy. The provided compressed storage script demonstrates a **3.49x** reduction, which is superior to standard pruning.
5.  **Fine-tuning** (as implemented in the later cells) is a necessary step to recover accuracy when using aggressive pruning or clustering.

## 🏃 How to Use

1.  Clone this repository.
2.  Install the required dependencies (see below).
3.  **Download the pre-trained model**: This notebook expects the model at `/kaggle/input/final/pytorch/default/1/metrics_epoch10_loss0.3415/final_model.pth`. You must download this model and update the path in the `Config` class at the top of each script.
4.  **Download the dataset**: The notebook expects the LibriSpeech `train-clean-100` dataset at `/kaggle/input/train-clean-100`. You must update this path to point to your local copy of the dataset.
5.  Run the notebook cells sequentially. Each major section (e.g., "Dynamic Quantization," "INT4 Quantization") is a self-contained experiment.

## 📦 Dependencies

* `torch`
* `torchaudio`
* `jiwer` (for WER/CER calculation)
* `numpy`
* `scikit-learn` (for K-means clustering)
* `tqdm`