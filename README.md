# LIC-TCM Art Anti-Smooth

This project fine-tunes the LIC-TCM synthesis transform (`g_s`) to preserve brushwork and line art. The [artwork study](docs/artwork-study.md) includes the decoder training recipe, rate–distortion curves and crop comparisons. The [CUDA profiling report](docs/profiling/README.md) measures service latency, GPU kernels and training steps on a GeForce RTX 5060 Ti.

## Quick start

Install a CUDA build of PyTorch for your GPU and the project dependencies. Download [the anti-smoothing weights](https://huggingface.co/ruwwww/lic-tcm-art-antismooth) into the repository root. The optimized backbone is included.

```bash
python -m pip install -r requirements.txt
python -m pip install numba triton tensorboard
python docs/profiling/capture.py codec image.png --checkpoint tcm_n128_005_art_antismooth.pth --steps 10
```

Replace `image.png` with your image. This times a 1024 × 1024 crop. Add `--mixed` for FP16 transforms. For full images, see the [service measurements](docs/profiling/README.md#service-results). The Gradio demo in `app.py` and the artwork scripts under `scripts/` use experiment-specific paths. Check their model and checkpoint locations before running them on another machine.

## FP16 batch compression

Use the [batch CLI](scripts/batch_tcm.py) for folders of PNG, JPEG or WebP artwork. It uses the bundled N128 model, CUDA Graphs, Triton and Numba. It keeps the service's tile layout and RGB conversion. Alpha and metadata are discarded.

```bash
python scripts/batch_tcm.py encode ./images ./packed --checkpoint tcm_n128_005_art_antismooth.pth
python scripts/batch_tcm.py decode ./packed ./restored --checkpoint tcm_n128_005_art_antismooth.pth
```

The CLI mirrors the directory tree and appends `.tcm` on encode and `.png` on decode. Existing outputs are skipped unless you pass `--overwrite`. Use the same weights for both commands. The [batch measurements and API guide](docs/profiling/batch.md) cover warm throughput, startup costs and comparison with the original FP16 outputs.

The [latest RTX 5060 Ti measurements](docs/profiling/fusion.md) show **183.95 ms per 1024 × 1024 tile** for a warmed batch of eight, including encode and decode. The [single-launch experiment](docs/profiling/one-graph.md) also measures a complete round trip in one CUDA graph and a single GPU kernel for batch entropy encoding.

## LIC-TCM backbone (CVPR 2023)

This is the Pytorch repository of the paper "[Learned Image Compression with Mixed Transformer-CNN Architectures](https://arxiv.org/abs/2303.14978)".

Please feel free to contact Jinming Liu (jmliu@toki.waseda.jp) or [Heming Sun](https://sun.ynu.ac.jp/) if you have any questions.

A TensorFlow2 implementation of [LIC-TCM](https://github.com/Nikolai10/LIC-TCM) is also provided by [Nikolai10](https://github.com/Nikolai10).

## Abstract
Learned image compression (LIC) methods have exhibited promising progress and superior rate-distortion performance compared with classical image compression standards. Most existing LIC methods are Convolutional Neural Networks-based (CNN-based) or Transformer-based, which have different advantages. Exploiting both advantages is a point worth exploring, which has two challenges: 1) how to effectively fuse the two methods? 2) how to achieve higher performance with a suitable complexity? In this paper, we propose an efficient parallel Transformer-CNN Mixture (TCM) block with a controllable complexity to incorporate the local modeling ability of CNN and the non-local modeling ability of transformers to improve the overall architecture of image compression models. Besides, inspired by the recent progress of entropy estimation models and attention modules, we propose a channel-wise entropy model with parameter-efficient swin-transformer-based attention (SWAtten) modules by using channel squeezing. Experimental results demonstrate our proposed method achieves state-of-the-art rate-distortion performances on three different resolution datasets (i.e., Kodak, Tecnick, CLIC Professional Validation) compared to existing LIC methods.

## Architectures
The overall framework.

<img src="./assets/tcm.png"  style="zoom: 33%;" />

The proposed entropy model.

<img src="./assets/entropy.png"  style="zoom: 33%;" />

## Evaluation Results
RD curves on Kodak.

<img src="./assets/res.png"  style="zoom: 33%;" />

## Training
In the code, N refers to 1/2 of C in the paper, as it represents the number of channels used to be input into the Tensformer and CNN networks respectively. Therefore, for the Small/Middle/Large model, N should be set as 64/96/128.
``` 
CUDA_VISIBLE_DEVICES='0' python -u ./train.py -d [path of training dataset] \
    --cuda --N 128 --lambda 0.05 --epochs 50 --lr_epoch 45 48 \
    --save_path [path for checkpoint] --save \
    --checkpoint [path of the pretrained checkpoint]
```

## Evaluation

Use `--real` to encode and decode actual bitstreams. Without it the script estimates bitrate from likelihoods.

```bash
python eval.py --checkpoint tcm_n128_005_art_antismooth.pth --data /path/to/images --cuda --real
```

## Pretrained Model
| N | Lambda | Metric | Link |
|--------|--------|--------|------|
| 128 | 0.05   | MSE    |   [link](https://drive.google.com/file/d/1TK-CPiD2QwtWJqZoT_OyCtnxdQ7UNP56/view?usp=share_link)   |
| 64 | 0.05   | MSE    |   [link](https://drive.google.com/file/d/1Quz6_jGJyaG6LMUbT4JuOhhQWxJN26Kh/view?usp=drive_link) |
| 64 | 0.025   | MSE    |   [link](https://drive.google.com/file/d/1rc4E2Rke1Jd8UnLq73NaXbfAdcBGGPKg/view?usp=drive_link) |
| 64 | 0.013   | MSE    |   [link](https://drive.google.com/file/d/1UbfQFsrr-Z6SrvZvpX4p1QPta5FCORZ5/view?usp=drive_link) |
| 64 | 0.0067   | MSE    |   [link](https://drive.google.com/file/d/17THA1IiPStSO6jG4h5clwkw0ySzgLZID/view?usp=drive_link) |
| 64 | 0.0035   | MSE    |   [link](https://drive.google.com/file/d/1x2rfIQAv8RsjM3zEByDdOZJtEcPU5XZT/view?usp=drive_link) |
| 64 | 0.0025   | MSE    |   [link](https://drive.google.com/file/d/1zpkW_MCkUWl8nRUlza0L7Fk7dXlXciZd/view?usp=drive_link) |


## Reconstructed Samples
<img src="./assets/visual.png"  style="zoom: 33%;" />

## Related Works
https://github.com/ZhengxueCheng/Learned-Image-Compression-with-GMM-and-Attention

https://github.com/Googolxx/STF

https://github.com/Nikolai10/SwinT-ChARM

Noted that when our work was completed, the SwinT-ChARM did not yet have the open source code. Therefore, we use our own reproduced results in the paper. For the entropy model in the reproduced code, we use a similar setup of convolutional layers in this code.



## Notes
This implementations are not original codes of our CVPR2023 paper, because are rearranged by us. This repo is a re-implementation, but the core codes are almost the same and results are also consistent with original results. 

## CUDA performance options

The default path preserves the upstream FP32 transform and bitstream behavior. This checkout adds optional CUDA acceleration for inference and training. The accelerated paths require a recent NVIDIA GPU and a PyTorch build with CUDA. Triton and Numba are optional. When unavailable, window attention and entropy coding fall back to the PyTorch and CompressAI implementations.

Install the optional acceleration packages in the active environment:

```bash
python -m pip install numba triton
```

### Inference

The profiling script accepts `--mixed` for FP16 inference. In Python, call `model.enable_mixed_transforms(torch.float16)` on the CUDA model and run under `torch.inference_mode()`. The image transforms use autocast and channels-last layout. The hyperprior and entropy prediction stay in FP32.

The optimized service measured in the report reads `TCM_FP16=1`. The repository's `eval.py` and `app.py` do not read this variable. FP16 changed both encoded bytes and reconstructed pixels in all eight recorded examples. Use FP32 when reproducing existing streams matters.

### Training

Set `TCM_BF16=1` to use BF16 autocast in the image transforms while retaining FP32 entropy model calculations:

```bash
TCM_BF16=1 CUDA_VISIBLE_DEVICES=0 python -u train.py \
    -d /path/to/training/dataset \
    --cuda --N 128 --lambda 0.05 --epochs 50 --lr_epoch 45 48 \
    --save_path /path/to/checkpoints --save \
    --checkpoint /path/to/pretrained_checkpoint.pth
```

BF16 training changes numerical behavior. Validate convergence and final rate-distortion performance against an FP32 run before adopting a checkpoint. Omit `TCM_BF16` for FP32 training. Training uses four data-loader workers by default, which can be overridden with `--num-workers`.

### Entropy coding and compatibility

The optional Numba rANS implementation is in `models/array_ans.py`. It emits streams compatible with CompressAI's existing rANS coder. Models can decode streams produced by either implementation. If Numba is missing, the code uses CompressAI's rANS implementation.

The optimized window attention kernel is in `models/window_attention.py` and is selected for CUDA FP16 inference when Triton is available. Other modes use the PyTorch attention implementation.

Checkpoint loading uses CPU staging to avoid holding an extra checkpoint copy in GPU memory. Existing checkpoint dictionaries with or without a `module.` prefix are supported through `TCM.load_checkpoint(path)`.

### Tests

Run the codec compatibility and CUDA attention tests with:

```bash
python -m unittest discover -s tests -v
```

The rANS test checks byte-for-byte compatibility with CompressAI. The Triton attention test runs when CUDA and Triton are installed and checks all supported head dimensions and shifted windows.

## Citation

```bibtex
@inproceedings{liu2023tcm,
  author = {Liu, Jinming and Sun, Heming and Katto, Jiro},
  title = {Learned Image Compression with Mixed Transformer-CNN Architectures},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={1--10},
  year = {2023}
}
```

