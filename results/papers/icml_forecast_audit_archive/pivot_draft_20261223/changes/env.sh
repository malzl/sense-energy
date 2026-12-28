#!/bin/bash
# the environment of the library example: Python 3.11, PyTorch 2.9.1 for the processor, NeuralForecast 3.4.1
set -e
S=/tmp/claude-1018/s/533246995823/scratchpad/nf; cd $S
export UV_CONCURRENT_BUILDS=2 UV_CONCURRENT_INSTALLS=4 UV_LINK_MODE=copy
uv venv --python 3.11 env
uv pip install --python env/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python env/bin/python neuralforecast==3.4.1 pyarrow
env/bin/python -c "import torch, neuralforecast, ray, pytorch_lightning as pl; print(torch.__version__, neuralforecast.__version__, ray.__version__, pl.__version__)"
