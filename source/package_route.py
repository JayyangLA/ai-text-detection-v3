"""Package V3 code, input snapshots and reports; never copy model weights or keys."""
from __future__ import annotations
import json
import zipfile
from pathlib import Path
from project import ROOT, atomic_json, file_sha


def main():
    destination = ROOT / 'deliverables/AI_Text_Detection_v3_Code_and_Inputs.zip'
    candidates = [ROOT / name for name in ['README.md', 'WORKSPACE_PATHS.md', 'config.json', 'requirements-detection.txt']]
    for directory in ['source', 'data', 'provenance']:
        candidates += [p for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    candidates += list((ROOT / 'deliverables').glob('*.md')) + list((ROOT / 'deliverables').glob('*.html')) + list((ROOT / 'deliverables').glob('*.json'))
    candidates += [ROOT / 'verification/native_detectors_report.json', ROOT / 'verification/generation/report.json']
    candidates = sorted(set(p for p in candidates if p.name not in ['PACKAGE_CONTENTS.json', 'package_verification.json']))
    if any(not p.is_file() for p in candidates):
        raise FileNotFoundError('A required package input is missing')
    files = {}
    for path in candidates:
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix in ['.bin', '.safetensors', '.pyc'] or path.name.startswith('.env'):
            raise ValueError('Unexpected weight/cache/credential file in code package')
        files[relative] = {'sha256': file_sha(path), 'bytes': path.stat().st_size}
    manifest = {'experiment_id': 'v3', 'package_scope': 'Code, generation data, local model references and offline reports; weights are external assets.', 'files': files}
    atomic_json(ROOT / 'deliverables/PACKAGE_CONTENTS.json', manifest)
    temporary = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in candidates:
            archive.write(path, 'ai-text-detection-v3/' + path.relative_to(ROOT).as_posix())
        archive.writestr('ai-text-detection-v3/PACKAGE_CONTENTS.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    temporary.replace(destination)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity failed')
        import hashlib
        for relative, expected in files.items():
            if hashlib.sha256(archive.read('ai-text-detection-v3/' + relative)).hexdigest() != expected['sha256']:
                raise ValueError('Packaged file mismatch: ' + relative)
    imported = json.loads((ROOT / 'provenance/import_manifest.json').read_text(encoding='utf-8'))
    original_checks = {entry['source']: file_sha(entry['source']) == entry['sha256_before_adaptation'] for entry in imported['files']}
    if not all(original_checks.values()):
        raise ValueError('An imported original changed since preparation')
    result = {'experiment_id': 'v3', 'zip': str(destination), 'bytes': destination.stat().st_size,
              'sha256': file_sha(destination), 'payload_files': len(files), 'zip_integrity': True,
              'all_payload_hashes_match': True, 'original_files_checked': len(original_checks),
              'original_files_unchanged': True, 'model_weights_included': False,
              'actual_api_calls': 0, 'actual_detector_inference': 0}
    atomic_json(ROOT / 'verification/package_verification.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
