"""Prepare, invert or replay film scans."""
import argparse
import json
import sys

from .display import LOOKS
from .geometry import FORMATS
from .invert import invert_batch
from .optics import GENERIC, SCANNERS
from .preprocess import check_output, export_density, prepare_batch


def main(argv=None):
    parser = argparse.ArgumentParser(prog='v5_pipeline', description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    batch = argparse.ArgumentParser(add_help=False)
    batch.add_argument('raw', nargs='+')
    batch.add_argument('--out', required=True)
    batch.add_argument('--rolls')
    batch.add_argument('--input-gamma', default='auto',
                       help='RGB scanner transfer: auto (metadata), srgb, or a positive gamma')
    batch.add_argument('--format', choices=FORMATS, default='auto')
    batch.add_argument('--workers', type=int, default=4)
    batch.add_argument('--no-sheets', action='store_true')
    batch.add_argument('--strict', action='store_true', help='Exit nonzero on failure or QA flag')
    inv = commands.add_parser('invert', parents=[batch], help='Render full-resolution sRGB positives')
    inv.add_argument('--scanner', choices=('auto', *SCANNERS), default='auto')
    inv.add_argument('--stock', default=GENERIC)
    inv.add_argument('--mode', choices=('roll', 'auto'), default='roll')
    inv.add_argument('--wb', choices=('auto', 'as_lit'), default='auto')
    inv.add_argument('--look', choices=LOOKS, default='film',
                     help='Display rendering, softer film with a paper floor (default) or punchier v5')
    inv.add_argument('--bw', action='store_true', help='Force silver on every frame')
    inv.add_argument('--rotate', type=int, choices=(0, 90, 180, 270), help='Clockwise degrees')
    inv.add_argument('--flip', action='store_true', help='Mirror after rotation')
    inv.add_argument('--tiff', action='store_true', help='Also write 16-bit sRGB TIFFs')
    inv.add_argument('--jpeg-quality', type=int, default=92)
    inv.add_argument('--target-mb', type=float, help='Choose one quality for all prints within this JPEG budget')
    commands.add_parser('prepare', parents=[batch], help='Survey, calibrate and audit RAW scans')
    export = commands.add_parser('export-density', help='Materialize float32 RGB optical density')
    export.add_argument('raw', nargs='+')
    export.add_argument('--prep', required=True)
    export.add_argument('--out', required=True)
    export.add_argument('--stems', help='Comma-separated frame stems')
    export.add_argument('--fmt', choices=('npy', 'tiff32'), default='npy')
    export.add_argument('--scale', type=int, choices=(1, 2, 3), help='Default to full resolution per CFA')
    export.add_argument('--orient', action='store_true')
    export.add_argument('--workers', type=int, default=4)
    commands.add_parser('check', help='Check a prepared directory').add_argument('out')
    args = parser.parse_args(argv)
    try:
        if args.action == 'invert':
            report = invert_batch(args.raw, args.out, rolls_path=args.rolls, format_hint=args.format,
                                  workers=args.workers, make_sheets=not args.no_sheets,
                                  scanner=args.scanner, stock=args.stock, mode=args.mode, wb=args.wb,
                                  bw=args.bw, look=args.look, rotate=args.rotate, flip=args.flip, tiff=args.tiff,
                                  jpeg_quality=args.jpeg_quality, target_mb=args.target_mb,
                                  input_gamma=args.input_gamma)
            print(json.dumps({k: v for k, v in report.items() if k != 'frames'}, ensure_ascii=False))
            return int(not report['count'] or (args.strict and not report['ok']))
        if args.action == 'export-density':
            result = export_density(args.raw, args.prep, args.out, args.stems, args.fmt,
                                    args.scale, args.orient, args.workers)
            print(json.dumps(result, ensure_ascii=False))
            return 0
        if args.action == 'prepare':
            prepare_batch(args.raw, args.out, args.rolls, args.format, args.workers, not args.no_sheets,
                          input_gamma=args.input_gamma)
        summary = check_output(args.out)
        print(json.dumps(summary, ensure_ascii=False))
        return int(not summary['ok'] and (args.action == 'check' or args.strict))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        print(f'v5_pipeline: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
