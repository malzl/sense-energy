# sourced by every run of study N: processor only, one thread per process, cores 20 to 23
S=/tmp/claude-1018/s/533246995823/scratchpad
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export RAY_USAGE_STATS_ENABLED=0 RAY_FOLDER=/tmp/claude-1018/s/533246995823/n RAY_AUTH_TOKEN_PATH=$S/nf/ray_token
