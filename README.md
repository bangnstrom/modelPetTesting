# Fieldcount: PET crowd counting

A small Rust web server and mobile-friendly HTML page for [Awiros/crowd-counting-and-localization](https://huggingface.co/Awiros/crowd-counting-and-localization). Upload a JPEG/PNG to get an estimated count, head-location dots, and a downloadable annotated PNG with the count. Inference happens locally on the machine running the server.

## Model analysis and design

The MIT-licensed release provides **PET_Finetuned.safetensors** (a PyTorch state dict), not an ONNX, TorchScript or mobile binary. Its official `test.py` uses the [PET](https://github.com/cxliu0/PET) architecture (VGG16-BN backbone and point-query transformer), RGB ImageNet normalization, and a 0.5 prediction threshold. Its points are normalized **(y, x)** values, converted by the release script to original-image **(x, y)** coordinates. The published evaluation caps the long side at 2560 pixels; this app defaults to 1024 to reduce memory and latency, which can change the estimate. The model is an estimator, not an exact headcount.

The server and web interface are Rust/HTML; **inference is the original Python/PyTorch implementation**, not a pure-Rust inference engine. The setup pins PET and the Hugging Face release, patches PET's hard-coded CUDA call to use the input device, and disables the redundant VGG pretrained initialization (the full released checkpoint is loaded strictly afterward). It runs inference on CPU and doesn't require CUDA or a cloud API. There is no conversion to ONNX or claim of acceleration.

## Run on Linux / ARM64

Requires a 64-bit Linux environment, Rust stable, Python 3.10–3.12 with `venv`, git, curl, and sufficient storage/RAM for PyTorch and the model. ARM64 Linux PyTorch/torchvision wheels must be available for your Python and OS. This is a local web server, not a native Android/iOS app: on a phone you need an ARM64 Linux environment capable of installing those dependencies (for example a compatible Linux container); stock Android/Termux and iOS are **not verified**. CPU performance and memory use vary substantially; the PET VGG model can be too heavy for some phones.

```sh
./scripts/setup.sh    # downloads dependencies and model; may require several GB
cargo run --release
# Open http://127.0.0.1:3000 on the host device
```

Setup accesses GitHub, Hugging Face and PyPI. `runtime/` and uploaded images are not checked into git. Setup can be rerun, but it manages the checkout in `runtime/PET`; don't put personal changes there. The pinned files are from PET commit `5b4dd7da8b11568a3305a88bb7c99a7fc831a998` and HF revision `b5e482a0108b1a9a1051078141fedc95446eb96b`.

For another device on a trusted network, use `BIND=0.0.0.0:3000 cargo run --release` and open the host's network address. **There is no authentication or TLS**; do not expose it to the public internet. HTTPS or localhost may be necessary for some mobile browser features. A lower `MAX_SIDE=512` may reduce memory and latency at a potential accuracy cost; valid values are 128–2560. Images are capped at 10 MB and 20 megapixels. One inference runs at a time; concurrent requests receive a busy response. The model is loaded afresh for each request, so startup and inference may be slow. Temporary files are deleted after the request, including on inference failure.

Advanced overrides: `PET_DIR`, `PET_PYTHON`, and `PET_WEIGHTS` must point to the prepared PET checkout, venv Python executable, and checkpoint respectively. Start from the repository root. Rust embeds the HTML at build time.

## Tests and limitations

`cargo test` tests image validation; GitHub Actions runs Rust tests and a release build on x86-64 and ARM64 Linux runners. It does **not** download the large model or validate numerical predictions. To check end-to-end on your target, run setup, launch the server and upload a crowd image, checking that the result and download have matching counts. The server rejects corrupt, tiny, oversized, and unsupported images. JPEG orientation metadata is not applied; the displayed output uses the same decoded pixels passed to the model. The program does not automatically benchmark or quantify accuracy, and has not been tested on a physical mobile device.
