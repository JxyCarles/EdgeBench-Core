FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && groupadd --gid 10001 bench \
    && useradd --uid 10001 --gid bench --no-create-home bench \
    && install -d -m 0750 -o bench -g bench /app/runtime
COPY backend ./backend
COPY artifacts/kernels.json artifacts/roofline.json artifacts/kv_bench.json artifacts/fsm_eval.json artifacts/llama_cpp_compare.json ./artifacts/
USER 10001:10001
EXPOSE 8767
CMD ["uvicorn","backend.app:app","--host","0.0.0.0","--port","8767"]
