"""Download the original source matrices and generate shared experiment inputs."""
from pathlib import Path
import hashlib
import json
import shutil
import urllib.request
import zipfile


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def source_matrices(config, folder, supplied=None):
    """Fetch only the four unchanged source MAT files; never substitute datasets."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    missing = []
    for dataset, entry in config['datasets'].items():
        target = folder / entry['filename']
        if not target.is_file() and supplied:
            origin = Path(supplied) / entry['filename']
            if not origin.is_file() or sha256(origin) != entry['sha256']:
                raise RuntimeError('Missing or different source matrix: ' + str(origin))
            shutil.copyfile(origin, target)
        if target.is_file():
            if sha256(target) != entry['sha256']:
                raise RuntimeError('Source matrix differs from paper input: ' + str(target))
        else:
            missing.append(dataset)
    if not missing:
        return folder
    archive = folder / '_source_download.zip'
    print('Downloading the original public source matrices (about 24 MB)...', flush=True)
    try:
        with urllib.request.urlopen(config['source_archive_url'], timeout=60) as response, archive.open('wb') as stream:
            shutil.copyfileobj(response, stream)
        with zipfile.ZipFile(archive) as source:
            for dataset in missing:
                entry = config['datasets'][dataset]
                names = [name for name in source.namelist() if Path(name).name == entry['filename']]
                if len(names) != 1:
                    raise RuntimeError('Expected one source matrix: ' + entry['filename'])
                content = source.read(names[0])
                if hashlib.sha256(content).hexdigest() != entry['sha256']:
                    raise RuntimeError('Downloaded source differs: ' + entry['filename'])
                (folder / entry['filename']).write_bytes(content)
    except Exception as error:
        raise RuntimeError('Automatic data download failed. Retry, or supply the four original MAT files with --data-root PATH. ' + str(error)) from error
    finally:
        if archive.exists():
            archive.unlink()
    return folder


def sparse_input(config, dataset, m, n, seed, root, data_root):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from sparse_recovery.data import SparseRecoveryDataConfig, load_or_generate_sparse_recovery_instance
    from sparse_recovery.common import spectral_norm_squared
    from initialization import build_shared_initial_x
    from types import SimpleNamespace

    root = Path(root)
    path = root / f'{dataset}_m{m}_n{n}_s{seed}.npz'
    recipe = json.dumps({key: config[key] for key in ('k','noise_level','vartheta','gamma_numerator','initialization_scale')}, sort_keys=True)
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['recipe']) != recipe:
                raise RuntimeError('Cached input settings differ; choose a new --output directory.')
        return path
    root.mkdir(parents=True, exist_ok=True)
    cfg = SparseRecoveryDataConfig(dataset=dataset, m=m, n=n, k=config['k'], seed=seed,
            gamma=config['gamma_numerator']/m, vartheta=config['vartheta'], noise_level=config['noise_level'],
            data_root=data_root, processed_root=root/'_build', force=True)
    with threadpool_limits(limits=1):
        instance = load_or_generate_sparse_recovery_instance(cfg)
        x0, init = build_shared_initial_x(dict(initialization=dict(mode='shared_random_dense', seed_source='trial_substream',
                scale=config['initialization_scale'], ensure_positive_denominator=True)), SimpleNamespace(seed=seed), instance, 1e-14)
        lf = float(spectral_norm_squared(instance.G))
    with np.load(cfg.processed_path(), allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    metadata = json.loads(str(arrays['metadata']))
    metadata['source_sha256'] = config['datasets'][dataset]['sha256']
    arrays.update(metadata=np.asarray(json.dumps(metadata, sort_keys=True)), x0=x0, L_f=np.asarray(lf),
                  initialization_metadata=np.asarray(json.dumps(init)), recipe=np.asarray(recipe))
    np.savez_compressed(path, **arrays)
    cfg.processed_path().unlink()
    return path


def sharpe_input(n, m1, m2, seed, root):
    import sys
    import numpy as np
    from threadpoolctl import threadpool_limits
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'sharpe/common'))
    from primitives import make_instance
    root = Path(root)
    path = root / f'n{n}_m1_{m1}_m2_{m2}_s{seed}.npz'
    if not path.is_file():
        root.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=1):
            A, r, C, x0 = make_instance(n, m1, m2, seed)
        np.savez_compressed(path, A=A, r=r, C=C, x0=x0)
    return path
