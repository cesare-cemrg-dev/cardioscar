#!/usr/bin/env bash
set -euo pipefail

# ===================================================================================
# CardioScar Docker Runner
# ===================================================================================
# A user-friendly wrapper for running the CardioScar Docker container.
# It maps one host data directory to '/data' inside the container.
# ===================================================================================

IMAGE_NAME="${CARDIOSCAR_IMAGE:-cemrg/cardioscar:latest}"
CACHE_DIR="${HOME}/.cache/cardioscar"
DOCKER_CACHE="/.cache/cardioscar"
ENTRYPOINT_FLAG=""   # empty means the image default: the `cardioscar` command

show_help() {
    cat <<'USAGE'
Usage: run_docker.sh [WRAPPER_OPTIONS] /path/to/data/dir COMMAND [COMMAND_OPTIONS]

A wrapper script to run the CardioScar Docker container.
It maps your data directory to '/data' inside the container.

IMPORTANT: All file paths in the command options must be relative to '/data',
           not host paths. The wrapper does not rewrite them for you.

Wrapper Options (must come BEFORE the data directory):
  --utils        Run the `cardioscar-utils` command instead of `cardioscar`.
  -h, --help     Show this message.

Commands (cardioscar):
  prepare, train, fine-tune, apply

Commands (cardioscar-utils, with --utils):
  image-to-slices

Example (train a model):
  ./run_docker.sh /host/path/to/subject01 train \
      --training-data /data/training_data.npz \
      --output /data/model.pth

Example (write VTK slice planes for ParaView):
  ./run_docker.sh --utils /host/path/to/subject01 image-to-slices \
      --image /data/lge.nii.gz \
      --output-dir /data/planes

Override the image with the CARDIOSCAR_IMAGE environment variable.
USAGE
}

# --- Parse this script's own options ---------------------------------------
# Only options BEFORE the data directory belong to the wrapper. Everything
# after it is forwarded verbatim, so a command option whose value happens to
# be "--utils" is never swallowed.
while [ $# -gt 0 ]; do
    case "$1" in
        --utils)
            ENTRYPOINT_FLAG="--entrypoint /usr/local/bin/cardioscar-utils"
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "Error: unknown wrapper option '$1'." >&2
            echo "Wrapper options must come before the data directory." >&2
            exit 1
            ;;
        *)
            break
            ;;
    esac
done

if [ $# -eq 0 ]; then
    show_help
    exit 1
fi

# --- Data directory ---------------------------------------------------------
DATA_DIR="$1"
if [ ! -d "$DATA_DIR" ]; then
    echo "Error: the first argument must be a valid directory to mount as your data volume." >&2
    echo "You provided: '$DATA_DIR'" >&2
    exit 1
fi
shift

if [ $# -eq 0 ]; then
    echo "Error: no command specified (e.g. 'train', or 'image-to-slices' with --utils)." >&2
    show_help
    exit 1
fi

# Resolve to an absolute path; docker rejects relative volume sources.
DATA_DIR="$(cd "$DATA_DIR" && pwd)"

mkdir -p "${CACHE_DIR}"

echo "--> Mounting data directory: '${DATA_DIR}' to '/data'."
echo "--> Mounting cache directory: '${CACHE_DIR}' to '${DOCKER_CACHE}'."
echo "--> Running image: ${IMAGE_NAME}"

# --- The core command -------------------------------------------------------
# ENTRYPOINT_FLAG is intentionally unquoted: it expands to two words, or none.
# HOME is redirected to the writable cache, because --user maps to a uid with
# no home directory inside the container.
docker run \
    --rm \
    --user "$(id -u):$(id -g)" \
    --env HOME="${DOCKER_CACHE}" \
    --volume="${DATA_DIR}:/data" \
    --volume="${CACHE_DIR}:${DOCKER_CACHE}" \
    ${ENTRYPOINT_FLAG} \
    "${IMAGE_NAME}" \
    "$@"
