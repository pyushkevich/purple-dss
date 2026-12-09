# purple DSS workers

Service `purple` 0.4.0 has two stages (see `service.json`):

| Stage | What it does | Worker |
| --- | --- | --- |
| `dl` | Deep learning tissue segmentation (`purple-mri run exvivo_dl`), on a GPU | `purple_dl_dss.py` |
| `surface` | Surface reconstruction, parcellation and atlas merges, on a CPU | not written yet |

The workers run as jobs of [dss-cluster-sched](https://github.com/pyushkevich/dss_cluster_sched)
(0.2.0 or later, which supports stages), one ticket per job.

## The `dl` worker

`purple_dl_dss.py` handles one ticket:

1. Downloads the workspace and finds the MRI by its tag `InputMRI_<CONTRAST>_<HEMI>`
   (exactly one layer must have exactly one of the eight tags).
2. Runs `purple-mri run exvivo_dl --contrast <contrast>` on it, on the GPUs that SLURM
   allocated to the job (`CUDA_VISIBLE_DEVICES`). They are passed to Docker by UUID,
   looked up with `nvidia-smi`, because the Docker daemon numbers the host's GPUs
   differently from a job whose devices SLURM constrains.
   While it runs, a watcher reads `timings/step_timings.tsv`, to which the container
   adds a row as each step finishes, and reports the ticket's progress (5% to 90%,
   weighted towards the nnU-Net predictions; `--progress-interval`, default 30 s).
3. Attaches the detailed tissue segmentation (`dl/11_final_merged`) to the ticket log,
   so the user has it before the surface stage finishes.
4. Uploads the complete DL root (`dl/`, plus `purple_run.json`) as `purple_dl.tar.gz`
   and passes the ticket on to the `surface` stage. The surface worker gets the archive
   with `dssp_download_stage_results(ticket, 'dl', dir)` and uses it as `--dl-dir`.

If purple-mri fails, the last 200 lines of its output are attached to the ticket and
the ticket is marked failed.

### Requirements on the GPU node

- Docker with NVIDIA GPU support, usable by the user the jobs run as, and the image
  pulled once: `purple-mri pull`.
- A Python environment with `purple-mri`, `itksnap-dss>=0.4.0` and `dss-cluster-sched>=0.2.0`:

  ```bash
  python3 -m venv /data/dss/purple-venv
  /data/dss/purple-venv/bin/pip install 'purple-mri==1.2.1' 'itksnap-dss>=0.4.0' 'dss-cluster-sched>=0.2.0'
  ```

The purple-mri container runs as root, so some of its outputs can only be deleted as
root. The worker falls back to deleting its work directory from a container.

### dss-cluster-sched configuration

```yaml
jobs:
  purple-dl:
    scheduler:
      queue: submit-gpu
      account: picsl
      duration: "04:00:00"
      cpus: 8
      gpus: 1
      memory: 64G
    environment:
      venv: /data/dss/purple-venv
    command: >-
      python /path/to/purple-dss/daemon/purple_dl_dss.py -s {server_url} -t {ticket}
      --stage {stage} -w {workdir} --no-login --threads 8
    defaults:
      workdir: /tmp/dss-purple-{server_key}-{ticket}

services:
  purple-dl:
    name: purple
    stage: dl          # only tickets in the 'dl' stage
    job: purple-dl
```

`--stage {stage}` makes the worker refuse a ticket that is not in the `dl` stage,
for example if `stage: dl` is missing from the service entry. Run
`python purple_dl_dss.py --help` for the other options (`--gpus`, `--image`,
`--keep-workdir`).
