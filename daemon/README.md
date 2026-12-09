# purple DSS workers

Service `purple` 0.4.0 has two stages (see `service.json`):

| Stage | What it does | Worker |
| --- | --- | --- |
| `dl` | Deep learning tissue segmentation (`purple-mri run exvivo_dl`), on a GPU | `purple_dl_dss.py` |
| `surface` | Surface reconstruction, parcellation and atlas merges, on a CPU | not written yet |

The branch `dl-only` of this repository is a single-stage variant, service `purple-dl`,
which only runs the `dl` stage, with the same worker (`--dl-only`).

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
3. Uploads a result workspace (`ticket_<id>_result.itksnap`): the input workspace plus
   - `dl/11_final_merged`, the detailed tissue segmentation, as a segmentation layer
     tagged `PurpleFinalMerged`, with the purple label table
     (`purple_exvivo_all_final_itksnap_labels.txt`, from purple-mri's `visualization/`);
   - `dl/12_surface_labels`, the input of surface reconstruction, as an overlay tagged
     `PurpleSurfaceLabels`. Its codes 0-10 are a different label scheme, and a
     workspace has a single label table.
4. With `--dl-only` (service `purple-dl`), marks the ticket successful: the workspace is
   the result. Otherwise passes the ticket on to the `surface` stage, which gets the
   workspace with `dssp_download_stage_results(ticket, 'dl', dir)`. The tagged MRI and
   the two layers are all that `purple-mri run exvivo_surface --dl-dir` needs
   (`<dl-dir>/11_final_merged/SUBJECT.nii.gz` and `<dl-dir>/12_surface_labels/SUBJECT.nii.gz`).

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
      --stage "{stage}" -w {workdir} --no-login --threads 8 {extra_args}
    defaults:
      workdir: /tmp/dss-purple-{server_key}-{ticket}
      extra_args: ""

services:
  purple-dl:
    name: purple
    stage: dl          # only tickets in the 'dl' stage
    job: purple-dl
  purple-dl-only:
    name: purple-dl    # the single-stage service from the dl-only branch
    job: purple-dl
    params: {extra_args: --dl-only}
```

`--stage "{stage}"` makes the worker refuse a ticket that is not in the `dl` stage,
for example if `stage: dl` is missing from the service entry. The quotes matter:
`{stage}` is empty for a single-stage service, which only `--dl-only` accepts. Run
`python purple_dl_dss.py --help` for the other options (`--gpus`, `--image`,
`--labels`, `--keep-workdir`).
