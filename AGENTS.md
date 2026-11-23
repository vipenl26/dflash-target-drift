use asd-ste100 standard
mention time only in ist format
models will be here '/home/vipen/Documents/viplol/models'
models should be downloaded here '/home/vipen/Documents/viplol/models'
use 'viplol' conda env
data will be here '/home/vipen/Documents/viplol/data'
data should be downloaded here '/home/vipen/Documents/viplol/data'

this machine (friday, rtx 3090 24 gb) is the main machine; keep the master copy of data, runs and logs here


use ssh praj for using a6000 for heavy runs and training
path is '/data/group_ravi/users/pratyush.jena/misc/flowday' -- put all data and files inside this directory (from 2026-11-18)
the old directory '/data/group_ravi/users/pratyush.jena/misc/flowdrift' has the earlier runs; do not put new files there

use specrnn conda env for praj

praj is temporary access; copy run outputs back to friday; do not keep the master copy on praj

use ssh harshajarvis (rtx 3090 24 gb, no slurm) for extra runs when the user says it is idle
path is '/home/harsha/viplol/friday-run' -- keep everything inside this directory
use viplol conda env for harshajarvis ('/home/harsha/miniconda3/envs/viplol/bin/python')
the gpu also drives a desktop (xorg, remote desktop); disk is nearly full (about 5 gb free on 2026-11-17)
copy run outputs back to friday; do not keep a second master copy on harshajarvis

document all experiments
