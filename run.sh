#!/bin/bash
set -eou pipefail

IMAGE_ID=$(
  sudo docker build --progress=plain -f Dockerfile \
    --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) . 2>&1 \
  | tee /dev/tty | sed -n 's/.* writing image \(sha256:[^ ]*\) done/\1/p'
)

sudo docker run \
  --rm -it --gpus all --network host --ipc host \
  -v $(pwd):/workspace -v ~/.aws:/home/docker/.aws \
  $IMAGE_ID
