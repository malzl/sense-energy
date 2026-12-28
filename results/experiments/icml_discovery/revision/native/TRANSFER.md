# Weekly PathFM forecasts for Ontario and Brazil

These instructions generate forecasts without reading any observed outcomes during model inference. The intermediate files contain public time series and are excluded from this archive. Run the commands from the directory with transfer_paths.sh, beside the transfer directory that contains weekly_transfer.py.

## Sources and environment

Obtain the seven IESO PUB_DemandZonal reports for 2019 through 2025 and the six ONS CURVA_CARGA reports for 2020 through 2025 as described in the [transfer data guide](../transfer/README.md). Set ONTARIO_RAW and BRAZIL_RAW to their respective directories. Both variables can point to the same raw directory. The scripts check each annual CSV against the two source manifests before use.

The [PathFM source](https://github.com/autogluon/PathFM/tree/8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b) and [PathFM-125M weights](https://huggingface.co/autogluon/pathfm-125m) from AutoGluon specify CC BY-NC 4.0 for the original material. We used the model for noncommercial research and distribute neither code from that project nor weights. The following commands obtain the source files and model if no local copies are available.

~~~sh
git clone https://github.com/autogluon/PathFM.git PathFM
git -C PathFM checkout --detach 8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b
mkdir -p model
for name in config.json model.safetensors
do
    curl -fL "https://huggingface.co/autogluon/pathfm-125m/resolve/main/$name" -o "model/$name"
done
~~~

The sampler checks the SHA-256 digests of both model files. The reference environment used Python 3.13 and the source directory on PYTHONPATH. This differs from a package installation with the upstream dependency pins. The following commands specify the main dependencies of our reference environment. The original run used an existing environment.

~~~sh
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1
python -m pip install chronos-forecasting==2.3.1 transformers==5.16.1 huggingface-hub==1.30.0 safetensors==0.8.0 numpy==2.5.3 pandas==2.3.3 einops==0.8.2
~~~

## Offline reproduction

Use a fresh private directory for SAMPLES. The wrapper selects GPU 0, sets offline mode for the model, builds all four context arrays, generates the forecasts and verifies the arrays. The wrapper uses the context preparation routines in the transfer directory and requires no separate Chronos-2 checkpoint.

~~~sh
SAMPLES=$(mktemp -d)
bash transfer_paths.sh PathFM model "$ONTARIO_RAW" "$BRAZIL_RAW" "$SAMPLES" cuda
~~~

For CPU inference, replace cuda with cpu. To rebuild the contexts and check existing raw path files, use check with an existing SAMPLES directory. The script refuses to overwrite an existing forecast during inference. Hardware and precision affect the path digests. The reference used a single NVIDIA A100 with automatic mixed precision. The checkpoint supports an input of 8,192 hourly values and receives the full 672 hours here. We checked the input to the model on a synthetic batch. Each of the 16 univariate cases in a full batch has 112 stratified sample paths, which the parallel sampler generates in one step. The first batch in each split must reproduce exactly under the same seed. A change to all the other histories must leave every sample path for the first history unchanged.

The four raw output arrays have dimensions case, path and hour. Ontario has 468 earlier and 2,511 later cases. Brazil has 208 earlier and 912 later cases. The final two dimensions are 112 and 168. The context array with the same prefix has 672 hourly readings per case. The scoring convention divides paths by the arithmetic mean of the corresponding context and clips negative draws to zero. The verification script checks the unmodified arrays against fingerprints.csv in C order. It reads no outcome arrays and computes no scores. The reference fingerprints were created after inference.

The verification run rebuilt the four context arrays in a fresh directory from all 13 annual files and compared them to the arrays used for inference. Every context digest and raw forecast digest matched. The reference samples were generated separately for Ontario and Brazil. The sampler resets its random stream for each batch, with a fixed key for the panel, split and row offset.
