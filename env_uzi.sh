export UZI_WORK=/home/tahiti/uzi
export HF_HOME=/home/tahiti/uzi/.hf
export HF_HUB_ENABLE_HF_TRANSFER=1

export nnUNet_raw=/home/tahiti/uzi/nnUNet_raw
export nnUNet_preprocessed=/home/tahiti/uzi/nnUNet_preprocessed
export nnUNet_results=/home/tahiti/uzi/nnUNet_results

export VENV_A100=/home/tahiti/Malashin_Projects/.venv_a100

if [ -d "$VENV_A100" ]; then
  source "$VENV_A100/bin/activate"
fi
