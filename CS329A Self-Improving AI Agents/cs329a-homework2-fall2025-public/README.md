# CS329 HW

## Self-study setup: Windows and free NVIDIA models (added; not part of the original homework)

1. **Python.** `uv venv .venv --python 3.12`, then `uv pip install --python .venv\Scripts\python.exe -r requirements.txt`
   (jupyterlab is not needed when VS Code runs the notebook). Register the kernel and select it in VS Code:
   `.venv\Scripts\python.exe -m ipykernel install --user --name cs329a-hw2 --display-name "cs329a-hw2 (Windows)" --env PYTHONUTF8 1`
2. **Docker.** Start Docker Desktop, then build the image as in the section below. The notebook's setup cell checks it.
3. **Key and models.** Copy `environment.env.example` to `environment.env`. It names the file that holds your
   `NVDA_API_KEY` line; the notebook reads only that line. The course's Together AI models are paid or retired, so the
   notebook uses free NVIDIA build models of similar size: `nemotron-3.5-bolt-e4b` (4B) to write and judge code,
   `nemotron-3.5-super-vl-120b-a12b` to write tests. Thinking is switched off in `openai_inference/litellm_models.py`.
4. **Fixes.** The sandbox's time limit now covers only the program, enforced inside the container; Docker's start-up
   gets its own 30 s allowance (after Docker Desktop idles, start-up alone could exceed the 2 s limit and fail correct
   code). A container that hangs is stopped (before, an endless loop kept running after the timeout). Requests to NVIDIA
   build are throttled to 40 a minute per model, with 6 attempts up to 60 s apart, and each request gives up after
   120 s (the free tier sometimes stalls one for minutes). The dataset is read as UTF-8. "Interrupt Kernel" works
   during long batches of requests.
5. **Free-tier budget.** The free tier limits more than speed. After about 650 requests to one model it refused almost
   every request for hours, even at 40 a minute, and a refused request is scored as a wrong answer. Count
   `Error in send_request` in a cell's output before trusting its score. For this reason cells 31 (pass@6 and pass@9)
   and 38 (the judge's score) are not measured yet in this notebook: rerun them when `nemotron-3.5-bolt-e4b` answers
   again.
   The test-data rows of `odd_count`, `get_row` and `separate_paren_groups` are broken (a multi-line `assert` became
   `== [, ...`), so no answer can pass those three problems.


## Environment Setup (conda + docker)

Download Docker from [here](https://www.docker.com/get-started/). This is necessary to run LLM-generated code, as it isolates the code in a container, making sure potentially harmful code does not directly impact your machine.

We recommend Python 3.11. Create a Conda environment to make package management easier (and download Conda [here](https://www.anaconda.com/download) if you haven't already). 

```bash
# Create & activate environment
conda create -n cs329-hw python=3.11 -y
conda activate cs329-hw

# Run this from the repo root; adjust path if your Dockerfile lives elsewhere
docker build -t humaneval-sandbox -f cs329_hw/run/Dockerfile.sandbox .

# Install Python deps
pip install -r requirements.txt
```
