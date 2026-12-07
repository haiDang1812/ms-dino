# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv --python 3.10

uv pip install "torch==2.5.1" "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cu121
uv pip install -r requirements.txt