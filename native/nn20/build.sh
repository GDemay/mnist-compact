#!/bin/sh
set -eu
cd "$(dirname "$0")"
as --64 -o digits.o digits.s
ld -static -T layout.ld -o digits digits.o
strip --strip-section-headers digits
rm -f digits.o
