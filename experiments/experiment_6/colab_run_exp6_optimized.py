# Run this file through `colab exec -f` in the persistent IPython kernel.
from pathlib import Path
import importlib.util
import subprocess
import sys
import tarfile

project = Path('/content/namethatllm_exp6_optimized')
project.mkdir(exist_ok=True)
with tarfile.open('/content/colab_exp6_optimized_bundle.tar.gz', 'r:gz') as bundle:
    bundle.extractall(project, filter='data')
missing = [name for name in ('torch', 'numpy', 'pandas', 'matplotlib', 'tokenizers')
           if importlib.util.find_spec(name) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', *missing], check=True)
import torch
assert torch.cuda.is_available(), 'CUDA GPU is required'
assert torch.cuda.is_bf16_supported(), 'BF16-capable GPU is required'
print('GPU:', torch.cuda.get_device_name(0), '| PyTorch:', torch.__version__, flush=True)
print('Kernel:', type(get_ipython()).__name__, flush=True)
script = project / 'experiments/experiment_6/experiment_6_optimized.py'
# %run executes in this IPython kernel, without spawning a training subprocess.
get_ipython().run_line_magic('run', str(script) + ' --self-test')
get_ipython().run_line_magic('run', str(script) +
    ' --variants dw_k3_eca_in --dtype bf16 --device cuda --skip-linear-probe'
    ' --cache-path ' + str(project / 'models/experiment_4/.cache/passages_prompt_group_vf0p200_s42.pt'))
