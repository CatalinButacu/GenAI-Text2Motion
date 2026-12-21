# make help
SHELL := powershell.exe
.SHELLFLAGS := -NoProfile -ExecutionPolicy Bypass -Command
export PYTHONPATH := src
export PYTORCH_CUDA_ALLOC_CONF := expandable_segments:True

PY := .\.venv\Scripts\python.exe
CLI := $(PY) -u -m text2motion.app.cli
PS := powershell -NoProfile -ExecutionPolicy Bypass -File

B ?= mamba
E ?= 60
NAME ?= dev
P ?= 0
PARTS ?=
CFG ?= configs/generator/gen_pilot_fsq8x1024.yaml
TOK ?= runs/checkpoints/tokenizer/fsq_g8_v1024.pt
GATE ?= runs/outputs/gates/$(B)_34m_overfit.json
CKPT ?= runs/checkpoints/generator/generator_$(B)_bs8_e60.pt
LEVEL ?= INFO

.DEFAULT_GOAL := help
.PHONY: help install kernel-restore kernel-build test lint fix types check clean gpu \
        data120 data-check prep corpus tok gate pre train twins ext100 dyn rvq resume \
        val eval eval-dyn bench serve studio health \
        pdf figs runs runs-apply lic graph last

help:
	@echo "Variables: B=mamba|transformer  E=epochs  P=pretrain epochs  NAME=run name  PARTS=role parts  CFG=config  CKPT=checkpoint  LEVEL=DEBUG|INFO"
	@echo ""
	@echo "SETUP     install    sync the environment from uv.lock"
	@echo "          kernel-restore  put back the saved Mamba CUDA kernel (third_party/mamba_kernel)"
	@echo "          kernel-build    rebuild the Mamba CUDA kernel, about 46 min (UNTESTED flags)"
	@echo "          check      lint and tests (the green gate)"
	@echo "          test lint fix types clean gpu"
	@echo "DATA      data120    the 120 fps master that configs/base.yaml reads; rate views are built on first use"
	@echo "          data-check check the master, the held-out clips and the 60 and 20 fps views; fails on any problem"
	@echo "          prep       AMASS and HumanML3D to 263 features (old 20 fps path)"
	@echo "          corpus     build the unlabeled AMASS pretraining corpus"
	@echo "          tok        encode the corpus into tokens"
	@echo "TRAIN     gate       overfit one batch (required before train)       make gate B=mamba"
	@echo "          pre        unconditional pretraining, one backbone         make pre B=mamba"
	@echo "          train      one short unguarded run                         make train B=mamba E=6 NAME=try1"
	@echo "          twins      guarded run: tokenizer, gates, twins, val scores  make twins PARTS='tokenizer/T generator/G' NAME=causal"
	@echo "                     with PARTS the tokenizer is trained unless TOK=<tokenizer.pt> is given"
	@echo "EVALUATE  val        validation metrics for one checkpoint           make val B=mamba CKPT=..."
	@echo "          eval       CITABLE test evaluation of the two twins (run one time)"
	@echo "          eval-dyn   test evaluation and naturalness of the dynamics checkpoints"
	@echo "          bench      streaming state and latency benchmark"
	@echo "RUN       studio     interactive viewer                              make studio B=mamba"
	@echo "          serve health"
	@echo "THESIS    pdf        build docs/paper/thesis.pdf"
	@echo "          figs       regenerate the figures"
	@echo "UPKEEP    runs       show which run folders continue which (dry run)"
	@echo "          runs-apply merge them"
	@echo "          lic        regenerate THIRD_PARTY_LICENSES.md"
	@echo "          last       last 5 metric rows of the newest run"
	@echo "          graph      update the code graph"
	@echo "HISTORY   ext100 dyn rvq resume   old twin scripts in scripts/training/historical"

install:
	uv sync --inexact --extra dev --extra prep --extra tracking

kernel-restore:
	Copy-Item third_party/mamba_kernel/selective_scan_cuda.cp312-win_amd64.pyd, third_party/mamba_kernel/mamba_ssm, third_party/mamba_kernel/mamba_ssm-2.3.2.post1.dist-info .venv/Lib/site-packages -Recurse -Force; uv pip install einops

kernel-build:
	$$env:CL = '/std:c++17 /Zc:preprocessor /D_USE_MATH_DEFINES'; $$env:NVCC_APPEND_FLAGS = '-Xcompiler /Zc:preprocessor -Xcompiler /D_USE_MATH_DEFINES'; $$env:MAMBA_FORCE_BUILD = 'TRUE'; uv pip install --no-build-isolation --no-deps ./third_party/mamba_ssm-2.3.2.post1-msvc; uv pip install einops

test:
	$(PY) -m pytest -q -m "not slow and not gpu"

lint:
	$(PY) -m ruff check .

fix:
	$(PY) -m ruff check --fix . ; $(PY) -m ruff format .

types:
	.\.venv\Scripts\pyright.exe --pythonpath $(PY)

check: lint test

clean:
	Get-ChildItem src,tests,scripts -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force -Confirm:$$false
	Remove-Item .pytest_cache,.ruff_cache -Recurse -Force -Confirm:$$false -ErrorAction SilentlyContinue

gpu:
	nvidia-smi

data120:
	$(PY) scripts/dataset/extract_amass_subsets.py --fps 120 --both --amass-raw data/amass_120
	$(PY) scripts/dataset/build_hml3d.py joints --fps 120 --amass-raw data/amass_120
	$(PY) scripts/dataset/build_heldout_60fps.py --fps 120 --no-stats --master data/HumanML3D_120fps --out data/HumanML3D_120fps_heldout

data-check:
	$(PY) scripts/dataset/check_data.py --folder data/HumanML3D_120fps --fps 120 --joints-only
	$(PY) scripts/dataset/check_data.py --folder data/views/HumanML3D_120fps_to_60fps_stride --fps 60 --master data/HumanML3D_120fps
	$(PY) scripts/dataset/check_data.py --folder data/HumanML3D_60fps_heldout --fps 60
	$(PY) scripts/dataset/check_data.py --folder data/HumanML3D_120fps_heldout --fps 120 --no-stats
	$(PY) scripts/dataset/check_data.py --folder data/views/HumanML3D_120fps_to_20fps_stride --fps 20 --master data/HumanML3D_120fps
	$(PY) scripts/dataset/check_data.py --folder data/BABEL_120fps --fps 120 --joints-only --texts data/BABEL_120fps/texts
	$(PY) scripts/dataset/check_data.py --folder data/views/BABEL_120fps_to_60fps_stride --fps 60 --master data/BABEL_120fps --texts data/BABEL_120fps/texts
	$(PY) scripts/dataset/check_data.py --folder data/HuMMan_120fps --fps 120 --joints-only --texts data/HuMMan_120fps/texts
	$(PY) scripts/dataset/check_data.py --folder data/views/HuMMan_120fps_to_60fps_stride --fps 60 --master data/HuMMan_120fps --texts data/HuMMan_120fps/texts
	$(PY) scripts/dataset/check_data.py --folder data/MotionOnly_120fps --fps 120 --joints-only --no-captions
	$(PY) scripts/dataset/check_data.py --folder data/views/MotionOnly_120fps_to_60fps_stride --fps 60 --master data/MotionOnly_120fps --no-captions

prep:
	$(CLI) --log_level $(LEVEL) prepare --config configs/default.yaml --stage all

corpus:
	$(CLI) --log_level $(LEVEL) prepare --config configs/default.yaml --corpus

tok:
	$(CLI) --log_level $(LEVEL) tokenize --config $(CFG) --tokenizer_ckpt $(TOK) --token_pack data/amass_tokens_fsq8x1024.npz

gate:
	$(CLI) --log_level $(LEVEL) sanity-overfit --config $(CFG) --backbone $(B) --tokenizer_ckpt $(TOK) --overfit_gate $(GATE)

pre:
	$(CLI) --log_level $(LEVEL) pretrain --config $(CFG) --backbone $(B) --epochs 20 --batch_size 8 --resume

train:
	$(CLI) --log_level $(LEVEL) train-generator --config $(CFG) --backbone $(B) --tokenizer_ckpt $(TOK) --overfit_gate $(GATE) --epochs $(E) --batch_size 8 --cfg_scale 6.0 --eval_every 6 --ckpt_name generator_$(B)_$(NAME).pt

twins:
	$(PS) scripts/training/run_twins.ps1 $(if $(PARTS),-Parts "$(PARTS)" $(if $(filter file,$(origin TOK)),,-TokenizerCkpt $(TOK)),-Config $(CFG) -TokenizerCkpt $(TOK)) -RunName $(NAME) -Epochs $(E) -PretrainEpochs $(P)

ext100:
	$(PS) scripts/training/historical/extend_twin_to_100ep_local.ps1

dyn:
	$(PS) scripts/training/historical/finetune_dynamics_twins_local.ps1 -Epochs $(E)

rvq:
	$(PS) scripts/training/historical/run_rvq_ablation_local.ps1

resume:
	$(PS) scripts/training/historical/resume_mamba60.ps1

val:
	$(CLI) --log_level $(LEVEL) evaluate --config $(CFG) --backbone $(B) --split val --ckpt $(CKPT) --tokenizer_ckpt $(TOK) --cfg_scale 6.0 --max_clips 600

eval:
	$(PS) scripts/evaluation/twin_test_eval.ps1 -NoWait

eval-dyn:
	$(PS) scripts/evaluation/dynamics_ablation_eval.ps1

bench:
	$(CLI) --log_level $(LEVEL) benchmark --config configs/generator/final100m_fsq8x1024.yaml

serve:
	$(CLI) --log_level $(LEVEL) serve --config $(CFG) --backbone $(B) --ckpt $(CKPT) --tokenizer_ckpt $(TOK)

studio:
	$(CLI) --log_level $(LEVEL) studio $(if $(filter file,$(origin CKPT)),--config configs/generator/a1/long_a1_120.yaml --model $(B),--config $(CFG) --backbone $(B) --ckpt $(CKPT) --tokenizer_ckpt $(TOK))

health:
	$(CLI) health

pdf:
	Push-Location docs/paper; xelatex -interaction=nonstopmode -output-directory=build thesis.tex | Out-Null; biber --input-directory build --output-directory build thesis | Out-Null; xelatex -interaction=nonstopmode -output-directory=build thesis.tex | Out-Null; xelatex -interaction=nonstopmode -output-directory=build thesis.tex | Select-String 'Output written'; Copy-Item build/thesis.pdf thesis.pdf -Force; Pop-Location

figs:
	$(PY) scripts/figures/plot_streaming_bench.py
	$(PY) scripts/figures/architecture_diagram.py

runs:
	$(PY) scripts/runs/merge_runs.py

runs-apply:
	$(PY) scripts/runs/merge_runs.py --apply

lic:
	$(PY) scripts/third_party/licenses/collect_licenses.py

last:
	Get-ChildItem runs/logs/train -Directory | Where-Object { Test-Path (Join-Path $$_.FullName 'metrics.jsonl') } | Sort-Object LastWriteTime | Select-Object -Last 1 | ForEach-Object { $$_.Name; Get-Content (Join-Path $$_.FullName 'metrics.jsonl') -Tail 5 }

graph:
	graphify update .
