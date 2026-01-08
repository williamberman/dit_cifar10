FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# install system dependencies
RUN apt-get update && apt-get install --no-install-recommends -y sudo wget ca-certificates git build-essential

# install uv, python, and base python packages
COPY --from=ghcr.io/astral-sh/uv:0.7.19 /uv /uvx /bin/
RUN uv python install -i /tmp/python-download 3.12.11 \
    && cp -r /tmp/python-download/cpython-*/* /usr/local/ \
    && rm -rf /tmp/python-download \
    && rm /usr/local/lib/python3.12/EXTERNALLY-MANAGED

RUN uv pip install --system --torch-backend=auto torch~=2.8.0 torchvision~=0.23.0 wandb datasets

# make docker user
ARG USER_ID
ARG GROUP_ID
RUN groupadd -g ${GROUP_ID} docker
RUN useradd -m -u ${USER_ID} -g ${GROUP_ID} docker
RUN echo 'docker ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/docker

USER docker
WORKDIR /workspace

ENTRYPOINT []
CMD ["/bin/bash"]