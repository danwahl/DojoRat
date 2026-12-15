# RoboDojo's sim image plus what RoboProbe's L3 harness needs on the client side.
# RoboProbe expects the simulator in a venv at ${ROBODOJO_ROOT}/.venv; the image keeps it
# in a conda env, so .venv points there and bin/activate activates it the conda way.
# AnimaSim's numpy and scipy come from Isaac Sim's env, and its only other dependency, typer, is for
# its CLI, so it installs with --no-deps.
FROM robodojo:cuda12.8
SHELL ["/bin/bash", "-lc"]
RUN source /root/miniconda3/etc/profile.d/conda.sh && conda activate RoboDojo && \
    python -m pip install --no-cache-dir "h5py==3.14.0" "openai==3.8.0" "anthropic==2.17.0" "pillow==12.3.0" && \
    python -m pip install --no-cache-dir --no-deps "animasim==0.5.1" && \
    ln -s /root/miniconda3/envs/RoboDojo /workspace/RoboDojo/.venv && \
    printf '%s\n' 'source /root/miniconda3/etc/profile.d/conda.sh' 'conda activate RoboDojo' \
      > /root/miniconda3/envs/RoboDojo/bin/activate
