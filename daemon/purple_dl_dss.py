#!/usr/bin/env python3
"""Runs the 'dl' stage of the purple DSS service for one ticket.

Meant to be run as a dss-cluster-sched job on a GPU node (see README.md in this
directory). It downloads the ticket's workspace, finds the MRI by its tag
(InputMRI_<CONTRAST>_<HEMI>), runs `purple-mri run exvivo_dl`, and passes the
complete DL output on to the 'surface' stage:

  - the DL output directory is uploaded as purple_dl.tar.gz, which the server keeps
    for the 'surface' stage (dssp_download_stage_results(ticket, 'dl', ...));
  - the detailed tissue segmentation is also attached to the ticket log, so the user
    has it before the surface stage finishes;
  - the ticket is passed on with dssp_complete_stage().

Requirements: itksnap-dss >= 0.4.0, purple-mri (the `purple-mri` command), and Docker
with NVIDIA GPU support on the node.
"""
import argparse
import collections
import csv
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading

import SimpleITK as sitk
from itksnap_dss.itksnap_dss import DSSClient
from itksnap_dss.itksnap_ws import WorkspaceWrapper

STAGE = 'dl'
CASE = 'SUBJECT'          # purple-mri case name: input is SUBJECT_0000.nii.gz
DL_ARCHIVE = 'purple_dl.tar.gz'
TAIL_LINES = 200

# Progress of the ticket's 'dl' stage: purple-mri runs from 5% to 90%, the rest is
# preparing the input and handing the results on
PROGRESS_START, PROGRESS_END = 0.05, 0.9

# Input tags from service.json: InputMRI_<CONTRAST>_<HEMI>
TAGS = {'InputMRI_%s_%s' % (c, h): (c.lower(), h.lower())
        for c in ('T2W', 'CISS', 'FLASH', 'T2STAR') for h in ('LH', 'RH')}


def find_input(ws: WorkspaceWrapper):
    """The tagged MRI: (path, contrast, hemisphere). Exactly one layer must carry
    exactly one of the input tags."""
    found = [(tag, key) for tag in TAGS for key in ws.find_layers_by_tag(tag)]
    if len(found) != 1:
        raise ValueError('Assign exactly one of the tags %s to the MRI (found %d)'
                         % (', '.join(TAGS), len(found)))
    tag, key = found[0]
    contrast, hemi = TAGS[tag]
    return ws.get_layer_actual_path(key), contrast, hemi


def docker_gpus():
    """GPU selector for `docker run --gpus`: the GPUs in CUDA_VISIBLE_DEVICES (set by
    SLURM for a job with --gres gpu:N), or all GPUs if it is not set.

    The Docker daemon runs outside the job and numbers the host's GPUs itself, while
    SLURM may renumber the job's GPUs from 0 (ConstrainDevices=yes). So the GPUs are
    passed to Docker by UUID, which nvidia-smi, running inside the job, reports for
    the job's own numbering."""
    ids = [i.strip() for i in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if i.strip()]
    if not ids:
        return 'all'
    if not all(i.startswith(('GPU-', 'MIG-')) for i in ids):
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader',
                                  '-i', ','.join(ids)],
                                 capture_output=True, text=True, check=True).stdout
            ids = [u.strip() for u in out.splitlines() if u.strip()]
        except (OSError, subprocess.CalledProcessError) as e:
            print('Warning: cannot get GPU UUIDs from nvidia-smi (%s); passing device '
                  'numbers %s to Docker, which may select other GPUs' % (e, ','.join(ids)),
                  flush=True)
    return 'device=%s' % ids[0] if len(ids) == 1 else '"device=%s"' % ','.join(ids)


def remove_tree(path, image=None):
    """Delete a directory. The purple container runs as root, so its outputs may
    not be deletable by this user; in that case delete them from a container."""
    if not os.path.exists(path):
        return
    try:
        shutil.rmtree(path)
    except PermissionError:
        from purple_mri.workflows import DEFAULT_IMAGE
        subprocess.run(['docker', 'run', '--rm', '--mount',
                        'type=bind,src=%s,dst=/target' % os.path.dirname(os.path.abspath(path)),
                        '--entrypoint', '/bin/rm', image or DEFAULT_IMAGE,
                        '-rf', '/target/' + os.path.basename(path)], check=True)


class ProgressWatcher(threading.Thread):
    """Follows the steps of a running `purple-mri run exvivo_dl` and reports the
    fraction of the work done.

    The purple container appends one row to <output>/timings/step_timings.tsv
    (columns stage, step, name, start_utc, end_utc, elapsed_seconds, exit_code) as
    each step finishes. The fraction done is the weight of the finished 'dl' steps
    over the expected total. The nnU-Net predictions take most of the time, so they
    weigh most. Steps not listed in STEP_WEIGHTS (e.g. Task278 for FLASH/T2*) count
    as predictions, and the total grows to include them, but the reported fraction
    never decreases."""

    # Steps of exvivo_dl in purple-mri's commands_nnunet_inference.sh
    STEP_WEIGHTS = {
        'setup': 0.2,   # initialize DL output
        '01': 4.0,      # Purple 10-label segmentation (Task283)
        '02': 1.0,      # component cleanup
        '03': 0.5,      # prepare topology input
        '04': 4.0,      # topology prediction (Task279)
        '05': 1.0,      # buried-sulcus removal
        '06': 4.0,      # MTL and amygdala subfields (Task269)
        '07': 4.0,      # subcortical structures (Task2732)
        '08': 1.0,      # merge and clean residual labels
    }
    OTHER_WEIGHT = 4.0
    EXTRA_EXPECTED = {'flash': 4.0, 't2star': 4.0}   # Task278 GM/WM refinement

    def __init__(self, output_dir, contrast, callback, interval=30.0):
        super().__init__(daemon=True)
        self.tsv = os.path.join(output_dir, 'timings', 'step_timings.tsv')
        self.extra = self.EXTRA_EXPECTED.get(contrast, 0.0)
        self.callback = callback
        self.interval = interval
        self.done = threading.Event()
        self.reported = 0.0

    def fraction(self):
        """Fraction of the work done, from the steps finished so far."""
        try:
            with open(self.tsv) as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
        except OSError:
            return 0.0
        finished = {r['step'] for r in rows if r.get('stage') == 'dl' and r.get('exit_code') == '0'}
        known = sum(self.STEP_WEIGHTS[s] for s in finished if s in self.STEP_WEIGHTS)
        other = self.OTHER_WEIGHT * len(finished - set(self.STEP_WEIGHTS))
        total = sum(self.STEP_WEIGHTS.values()) + max(self.extra, other)
        return min(1.0, (known + other) / total)

    def check(self):
        f = self.fraction()
        if f > self.reported:
            self.reported = f
            try:
                self.callback(f)
            except Exception as e:      # e.g. the server is briefly unreachable
                print('Warning: could not report progress: %s' % e, flush=True)

    def run(self):
        while not self.done.wait(self.interval):
            self.check()

    def stop(self):
        self.done.set()
        self.join()
        self.check()


def write_3d_mri(src, dst):
    """Write the MRI as the single-channel 3-D NIfTI image that purple-mri requires.
    ITK-SNAP may save a layer as 4-D with one time point, or with one vector
    component, and in any format it reads; purple-mri rejects all of these."""
    img = sitk.ReadImage(src)
    if img.GetNumberOfComponentsPerPixel() > 1:
        raise ValueError('The MRI has %d components per voxel; purple needs a single-channel '
                         'image' % img.GetNumberOfComponentsPerPixel())
    if img.GetDimension() == 4:
        if img.GetSize()[3] != 1:
            raise ValueError('The MRI is a 4-D image with %d time points; purple needs a '
                             'single 3-D image' % img.GetSize()[3])
        img = sitk.Extract(img, list(img.GetSize()[:3]) + [0], [0, 0, 0, 0],
                           sitk.ExtractImageFilterDirectionCollapseToSubmatrix)
    if img.GetDimension() != 3 or min(img.GetSize()) < 2:
        raise ValueError('The MRI must be a 3-D volume, got size %s'
                         % 'x'.join(map(str, img.GetSize())))
    sitk.WriteImage(img, dst, useCompression=True)


def run_purple(cmd):
    """Run a command, echoing its output to the job log. Returns (exit code, the
    last lines of output)."""
    print('Running: ' + ' '.join(cmd), flush=True)
    tail = collections.deque(maxlen=TAIL_LINES)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors='replace')
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line)
    return proc.wait(), ''.join(tail)


def handle_ticket(dss: DSSClient, ticket: int, workdir: str, threads: int, gpus: str,
                  image: str = None, keep_temp: bool = False,
                  progress_interval: float = 30.0) -> bool:
    print('Processing ticket %d, stage %s, in %s' % (ticket, STAGE, workdir), flush=True)
    input_dir, mri_dir, out_dir = (os.path.join(workdir, d) for d in ('input', 'mri', 'output'))
    try:
        try:
            # A retried ticket may reuse the work directory: start clean
            for d in (input_dir, mri_dir, out_dir):
                remove_tree(d, image)
            os.makedirs(input_dir)
            os.makedirs(mri_dir)

            # Get the workspace and the tagged MRI
            dss.dssp_download_ticket(ticket, input_dir)
            ws_files = [f.path for f in os.scandir(input_dir) if f.name.endswith('.itksnap')]
            if len(ws_files) != 1:
                raise ValueError('Ticket does not contain an ITK-SNAP workspace')
            mri, contrast, hemi = find_input(WorkspaceWrapper(ws_files[0]))

            # purple-mri wants a 3-D <case>_0000.nii.gz in its own input directory (a
            # real file: it rejects symbolic links that point outside of it)
            write_3d_mri(mri, os.path.join(mri_dir, CASE + '_0000.nii.gz'))
            dss.dssp_log(ticket, 'info', 'Running purple-mri deep learning segmentation '
                         '(%s, %s hemisphere)' % (contrast.upper(), hemi.upper()))
            dss.dssp_set_progress(ticket, PROGRESS_START)

            # Run the DL stage, reporting progress as its steps finish
            cmd = ['purple-mri', 'run', 'exvivo_dl', '--contrast', contrast,
                   '--input', mri_dir, '--output', out_dir,
                   '--threads', str(threads), '--gpus', gpus]
            if image:
                cmd += ['--image', image]
            watcher = ProgressWatcher(
                out_dir, contrast, interval=progress_interval,
                callback=lambda f: dss.dssp_set_progress(
                    ticket, PROGRESS_START + f * (PROGRESS_END - PROGRESS_START)))
            watcher.start()
            try:
                rc, tail = run_purple(cmd)
            finally:
                watcher.stop()
            dl_dir = os.path.join(out_dir, 'dl')
            if rc != 0 or not os.path.exists(os.path.join(dl_dir, 'STRUCTURES_COMPLETE')):
                fn_tail = os.path.join(workdir, 'purple_output.txt')
                with open(fn_tail, 'w') as f:
                    f.write(tail)
                dss.dssp_attach(ticket, 'purple-mri output (last %d lines)' % TAIL_LINES,
                                fn_tail, 'text/plain')
                raise RuntimeError('purple-mri exvivo_dl failed (exit code %d)' % rc
                                   if rc != 0 else 'purple-mri exvivo_dl did not complete')
            dss.dssp_set_progress(ticket, PROGRESS_END)

            # Give the user the detailed tissue segmentation right away
            seg = os.path.join(dl_dir, '11_final_merged', CASE + '.nii.gz')
            if os.path.exists(seg):
                dss.dssp_attach(ticket, 'Tissue segmentation (purple_dl_segmentation.nii.gz)',
                                seg, 'application/gzip')
                dss.dssp_log(ticket, 'info', 'Deep learning segmentation complete; the tissue '
                             'segmentation is attached. Surface reconstruction comes next.')

            # Pass the complete DL output, and the run record, on to the surface stage
            archive = os.path.join(workdir, DL_ARCHIVE)
            with tarfile.open(archive, 'w:gz') as tar:
                tar.add(dl_dir, arcname='dl')
                run_json = os.path.join(out_dir, 'purple_run.json')
                if os.path.exists(run_json):
                    tar.add(run_json, arcname='purple_run.json')
            dss.dssp_upload_files(ticket, [archive])
            dss.dssp_set_progress(ticket, 1.0)
            dss.dssp_complete_stage(ticket)
            print('Ticket %d passed on to the surface stage' % ticket, flush=True)
            return True

        except Exception as e:
            import traceback
            traceback.print_exc()
            dss.dssp_log(ticket, 'error', str(e))
            dss.dssp_set_status(ticket, 'failed')
            return False

    finally:
        # The ticket is no longer ours: never let cleanup change the exit status
        if keep_temp:
            print('Keeping work directory %s' % workdir)
        else:
            try:
                remove_tree(workdir, image)
            except Exception as e:
                print('Warning: could not remove %s: %s' % (workdir, e))


def main():
    p = argparse.ArgumentParser(description="Run the 'dl' stage of the purple DSS service for one ticket")
    p.add_argument('-s', '--server', required=True, help='DSS server URL')
    p.add_argument('-t', '--ticket', type=int, required=True, help='DSS ticket number')
    p.add_argument('--stage', default=STAGE,
                   help="Stage of the ticket when it was claimed (dss-cluster-sched's {stage}); "
                        "must be 'dl'")
    p.add_argument('-w', '--workdir', help='Work directory (default: a new temporary directory)')
    p.add_argument('--keep-workdir', action='store_true', help='Keep the work directory')
    p.add_argument('--threads', type=int, default=8, help='CPU threads for purple-mri')
    p.add_argument('--gpus', default=None,
                   help="Docker GPU selector (default: the GPUs SLURM allocated, else 'all')")
    p.add_argument('--image', default=None, help='purple-mri Docker image (default: purple-mri\'s)')
    p.add_argument('--progress-interval', type=float, default=30.0,
                   help='Seconds between checks of purple-mri progress (default: 30)')
    p.add_argument('-k', '--no-verify', action='store_true', help='Do not verify SSL certificates')
    p.add_argument('--no-login', action='store_true',
                   help="Use dss-cluster-sched's session instead of logging in")
    args = p.parse_args()

    if args.stage != STAGE:
        print("This script runs the '%s' stage, but the ticket was claimed in stage %r; "
              "check the 'stage' of this service in the dss-cluster-sched config"
              % (STAGE, args.stage), file=sys.stderr)
        sys.exit(2)

    workdir = os.path.abspath(args.workdir) if args.workdir else \
        tempfile.mkdtemp(prefix='dss-purple-dl-%d-' % args.ticket)
    os.makedirs(workdir, exist_ok=True)

    if args.no_login:
        from dss_cluster_sched.jobwrap import connect
        dss = connect()
    else:
        dss = DSSClient(args.server, verify=not args.no_verify)
        dss.login_if_needed()

    ok = handle_ticket(dss, args.ticket, workdir, threads=args.threads,
                       gpus=args.gpus or docker_gpus(), image=args.image,
                       keep_temp=args.keep_workdir, progress_interval=args.progress_interval)
    sys.exit(0 if ok else 255)


if __name__ == '__main__':
    main()
