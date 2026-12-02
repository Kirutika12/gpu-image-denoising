
#!/bin/bash

set -e

make clean
make

./image_denoise.exe images/Lena.png results/denoised
