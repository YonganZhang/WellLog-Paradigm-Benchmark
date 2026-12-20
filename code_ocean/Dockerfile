FROM python:3.10-slim
WORKDIR /workspace
RUN pip install --no-cache-dir numpy==2.2.6 pandas==2.3.3 scipy==1.15.3
COPY results /workspace/results
COPY code_ocean /workspace/code_ocean
ENTRYPOINT ["bash", "/workspace/code_ocean/run"]
