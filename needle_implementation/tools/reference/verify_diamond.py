"""Verify exported DIAMOND arrays and metadata using NumPy, without PyTorch."""
import argparse
from pathlib import Path

from fixture_io import verify_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--compare', type=Path, help='Require identical logical archives and auxiliary reports in another full export')
    args = parser.parse_args()
    manifest = verify_directory(args.directory)
    if args.compare:
        other = verify_directory(args.compare)
        if (manifest['archives'] != other['archives']
                or manifest['files_sha256'] != other['files_sha256']):
            raise ValueError('reference exports differ')
        print('Independent exports match exactly by logical array and auxiliary file hashes.')
    count = sum(len(items) for items in manifest['archives'].values())
    print(f'Verified {len(manifest["archives"])} archives, {count} arrays and auxiliary file hashes.')
    external = manifest.get('external_archives', {})
    if external:
        print(f'{len(external)} large archives are cached separately; verify the full local export to check them.')


if __name__ == '__main__':
    main()
