#!/usr/bin/env python3
"""Read-only GPU/dataset/preset checker for the Nano-U team's training kit."""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description='Check Nano-U GPU prerequisites without training')
    parser.add_argument('--preset', default='team-gpu-updated')
    parser.add_argument('--require-gpu', action='store_true')
    parser.add_argument('--require-data', action='store_true')
    parser.add_argument('--require-free-models', action='store_true')
    parser.add_argument('--require-teacher', action='store_true')
    args = parser.parse_args()
    problems = []
    print('Repository:', ROOT)
    print('Python:', sys.executable, sys.version.split()[0])
    if not (ROOT/'config/base.yaml').exists():
        problems.append('Missing config/base.yaml: place this kit INSIDE the Nano-U repository')
    if not (ROOT/'src/nanou').exists():
        problems.append('Missing src/nanou: not inside Nano-U repository')
    if importlib.util.find_spec('yaml') is None:
        problems.append('Missing PyYAML: install repository requirements in the active environment')
    if problems:
        for p in problems:print('ERROR:',p)
        raise SystemExit(2)
    from nanou.config import resolve
    conf=resolve(preset=args.preset)
    student=conf.for_model('nanou')
    teacher=conf.for_model('bu_net')
    print('Preset:',conf.path)
    print('Dataset:', conf.data_root)
    print('Model output:',conf.models_dir)
    print('Results output:',conf.output_dir)
    print('Epochs max:',student.epochs)
    print('Teacher batch:',teacher.batch_size, 'Student batch:', student.batch_size)
    print('KD:',student.use_distillation,'QAT:',student.qat_enabled)
    print('Teacher weights for ablation:',student.teacher_weights)
    if not student.use_distillation or not student.qat_enabled:
        problems.append('This preset is intended for KD+QAT, but settings differ')
    if args.require_data:
        expected = {'train':1267,'val':362,'test':181}
        for split,n in expected.items():
            for kind in ('img','mask'):
                folder=Path(conf.data_root)/split/kind
                count=len(list(folder.glob('*.png'))) if folder.is_dir() else 0
                print(f'{split}/{kind}: {count} PNG')
                if count != n:
                    problems.append(f'{folder}: expected {n} PNG, got {count}')
    if args.require_free_models:
        # Besides protecting model files, protect prior results/logs from a partial run.
        if Path(conf.output_dir).exists():
            problems.append(f'Output results directory already exists: {conf.output_dir}; use a new preset/output instead of overwriting it')
        if Path(conf.models_dir).exists():
            problems.append(f'Model directory already exists: {conf.models_dir}; use a new preset/output instead of overwriting it')
        from nanou.preflight import require_free_outputs, quant_params_path
        md=Path(conf.models_dir)
        all_outputs=[md/'bu_net.h5',md/'nanou.h5',md/'nanou.tflite',quant_params_path(md,'nanou')]
        try:require_free_outputs(all_outputs,rerun='choose a new preset/model directory')
        except Exception as e:problems.append(str(e))
    if args.require_teacher and not Path(student.teacher_weights).is_file():
        problems.append(f'Missing Teacher: {student.teacher_weights}; finish team-gpu-updated first')
    if args.require_gpu:
        import tensorflow as tf
        gpus=tf.config.list_physical_devices('GPU')
        print('TensorFlow version:',tf.__version__,'GPUs:',gpus)
        if not gpus: problems.append('TensorFlow sees NO GPU. STOP training; fix CUDA/Blackwell support first.')
    if problems:
        for issue in problems: print('ERROR:',issue)
        raise SystemExit(2)
    print('PASS: all requested checks completed')

if __name__=='__main__': main()
