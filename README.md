# LLM Study

논문을 읽고 PyTorch 로 직접 구현해 보는 공부 저장소.

| 폴더 | 내용 |
|---|---|
| [Transformer_study](Transformer_study) | Attention Is All You Need: self/multi-head attention, Transformer, 사전학습 가중치로 한->영 번역 |
| [GPT-1](GPT-1) | Improving Language Understanding by Generative Pre-Training: GPT-1 구현, 원본 가중치 검증, 소설로 미니 사전학습 |

## 환경 설정

폴더마다 독립된 `.venv` 를 만든다. `setup_env.sh` 가 가상환경 생성, `requirements.txt` 설치, Jupyter 커널 등록까지 한다.

```bash
./setup_env.sh                    # requirements.txt 가 있는 모든 폴더
./setup_env.sh GPT-1              # 폴더 하나
./setup_env.sh --recreate GPT-1   # .venv 를 지우고 새로 (폴더를 옮기거나 이름을 바꾼 뒤)

cd GPT-1 && source .venv/bin/activate   # 프롬프트에 (GPT-1) 이 보이면 OK
python check_env.py
```

GPU 는 코드에서 자동 선택한다: CUDA(NVIDIA) -> MPS(Apple Silicon) -> CPU.

### macOS (Apple Silicon)

Homebrew Python 3.14 를 쓴다: `brew install python@3.14`

### Windows (WSL2 + NVIDIA GPU)

1. Windows 에 최신 NVIDIA 드라이버만 설치한다. WSL 안에는 리눅스용 드라이버를 설치하지 않는다
   (Windows 드라이버가 WSL 에 GPU 를 그대로 넘겨준다).
2. PowerShell(관리자): `wsl --install -d Ubuntu-24.04` 후 재부팅
3. Ubuntu 에서:
   ```bash
   nvidia-smi                                   # GPU 가 보이면 OK
   sudo apt update && sudo apt install -y python3-venv python3-pip git
   git clone <이 저장소 URL> ~/LLM_Study        # Windows 드라이브(/mnt/c) 말고 WSL 홈에 둘 것: 훨씬 빠름
   cd ~/LLM_Study && ./setup_env.sh
   cd GPT-1 && source .venv/bin/activate && python check_env.py   # CUDA 사용 가능: True
   ```
   리눅스용 `torch` 휠에는 CUDA 런타임이 포함되어 있어 CUDA Toolkit 을 따로 설치할 필요가 없다.

## 다시 만들어야 하는 파일 (git 에 올리지 않음)

| 파일 | 만드는 방법 |
|---|---|
| `GPT-1/data/openai_gpt/` (원본 GPT-1 가중치, 토크나이저) | `python pretrained.py --check` 등 처음 실행할 때 자동 다운로드 |
| `GPT-1/data/books/` (학습 데이터) | `python prepare_data.py` |
| `GPT-1/checkpoints/*.pt` (학습한 모델) | `python train.py` |
| `Transformer_study/opus_mt_ko_en/` (번역 가중치) | `python translate.py` 처음 실행할 때 자동 다운로드 |
