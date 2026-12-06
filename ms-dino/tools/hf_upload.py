"""Push submission masks to a HuggingFace dataset repo, then free local disk.

Separated from the pipeline because it is logistics, not method. Uploading per
image would hit HF rate limits (one commit each), so this pushes one
``(category, split)`` block at a time: 16 commits, and only one split's worth of
files on local disk at a time.

A manifest is kept because ``--hf_delete`` removes the local files after a
successful push, which makes the usual ``--resume`` file check useless.
"""
import os
import shutil
import time


def manifest_path(out_dir):
    return os.path.join(out_dir, 'hf_uploaded.txt')


def was_done(out_dir, key):
    path = manifest_path(out_dir)
    if not os.path.exists(path):
        return False
    with open(path, encoding='utf-8') as fh:
        return key in fh.read().split()


def mark_done(out_dir, key):
    with open(manifest_path(out_dir), 'a', encoding='utf-8') as fh:
        fh.write(key + '\n')


def push_split(args, category, split, tiff_dir, png_dir, log):
    """Upload both directories of one (category, split), then delete locally."""
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.hf_repo, repo_type='dataset',
                    private=bool(args.hf_private), exist_ok=True)

    for local, prefix in ((tiff_dir, 'anomaly_images'),
                          (png_dir, 'anomaly_images_thresholded')):
        if not os.path.isdir(local):
            continue
        n = len([x for x in os.listdir(local) if not x.startswith('.')])
        dest = f'{prefix}/{category}/{split}'
        for attempt in range(1, args.hf_retry + 1):
            try:
                api.upload_folder(folder_path=local, path_in_repo=dest,
                                  repo_id=args.hf_repo, repo_type='dataset',
                                  commit_message=f'{category}/{split} {prefix} ({n} files)')
                log(f'    [HF] pushed {n} files -> {args.hf_repo}:{dest}')
                break
            except Exception as e:
                log(f'    [HF] attempt {attempt}/{args.hf_retry} failed on {dest}: '
                    f'{type(e).__name__}: {e}')
                if attempt == args.hf_retry:
                    raise
                time.sleep(15 * attempt)

    if args.hf_delete:
        for local in (tiff_dir, png_dir):
            shutil.rmtree(local, ignore_errors=True)
        log(f'    [HF] removed local {category}/{split}')
