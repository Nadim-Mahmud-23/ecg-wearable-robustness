#!/bin/bash
cd "$(dirname "$0")/.."
AWS=".venv/bin/aws"
s(){ "$AWS" s3 --no-sign-request --only-show-errors "$@"; }
set -x
# NSTDB is not on the S3 mirror: fetch the three noise records from physionet.org
(mkdir -p data/raw/nstdb && cd data/raw/nstdb && for r in bw em ma; do for e in dat hea; do curl -sSfO "https://physionet.org/files/nstdb/1.0.0/$r.$e"; done; done)
s cp s3://physionet-open/challenge-2017/1.0.0/training2017.zip data/raw/challenge-2017/
s cp s3://physionet-open/challenge-2017/1.0.0/REFERENCE-v3.csv data/raw/challenge-2017/
(cd data/raw/challenge-2017 && unzip -q -o training2017.zip && rm training2017.zip)
s sync s3://physionet-open/ptb-xl/1.0.3/ data/raw/ptb-xl-1.0.3/ --exclude "records100/*" --exclude "SHA256SUMS.txt"
s cp s3://physionet-open/ecg-arrhythmia/1.0.0/ConditionNames_SNOMED-CT.csv data/raw/ecg-arrhythmia-1.0.0/
for d in 01 02 03 04 05 06 07 08 09 10 11; do s sync s3://physionet-open/ecg-arrhythmia/1.0.0/WFDBRecords/$d/ data/raw/ecg-arrhythmia-1.0.0/WFDBRecords/$d/; done
echo DOWNLOADS_DONE
