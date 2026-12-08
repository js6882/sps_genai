FROM python:3.12-slim-bookworm AS common

WORKDIR /code
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt

FROM common AS prepare
RUN python -m pip install --no-cache-dir pyarrow==26.0.1
COPY prepare_base.py ./
ENTRYPOINT ["python", "prepare_base.py"]

FROM common AS serve
COPY main.py train_rl.py questions.py ./
COPY results/adapter/adapter_config.json results/adapter/adapter_model.safetensors ./results/adapter/
ENV GPT2_BASE_DIR=/models/gpt2-nectar
EXPOSE 80
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]
