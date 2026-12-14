#!/bin/bash
#PBS -q regular-g
#PBS -W group_list=gp14
#PBS -o /work/gp14/p14000/job/integrate.out
#PBS -j oe
#PBS -l select=1
#PBS -l walltime=04:00:00

cd /work/gp14/p14000/qft-ntrunc
source .venv/bin/activate
cd scripts
python integrate.py --num-sites 24 --lsp 1. --mass 0.4 --coupling 0.4 --out /work/gp14/p14000/data/qft-ntrunc
